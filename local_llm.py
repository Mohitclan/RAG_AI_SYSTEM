# Let's import these libraries
import torch  # PyTorch, the backend for transformers
from transformers import AutoModelForCausalLM
from transformers import TextStreamer, TextIteratorStreamer
from transformers import AutoTokenizer
from threading import Thread
from pdf_reader import PdfReader
from local_embedding import LocalEmbedding
import os
from dotenv import load_dotenv
from huggingface_hub import get_token


class AiModel():

    GPU_MODEL = "Qwen/Qwen2.5-3B-Instruct"
    CPU_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

    def __init__(self, model_name: str | None = None):
        '''
            initializing my AiModel class where we need the model name to create a tokenizer and a model
            the tokenizer will transform our text into numbers for our model to understand then will transform the numbers from the model to text so we understand it
            the model is the LLM that will think and give us the answers to our questions
        '''
        load_dotenv()
        self.has_gpu = torch.cuda.is_available()
        self.model_name = model_name or os.environ.get("LLM_MODEL") or (
            self.GPU_MODEL if self.has_gpu else self.CPU_MODEL
        )
        print("running checks to make sure everything is good...")
        self.hugging_face_auth()
        self.hardware_check()
        print(f"Loading {self.model_name} — first run downloads model files from Hugging Face...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if self.has_gpu:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype="auto",
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )
            self.model.to("cpu")
        print(f"Model ready: {self.model_name}")
    

    def hardware_check(self):
        '''
            making sure we are working on a local GPU rather than CPU to take advantage of Local LLMs
        '''
        if self.has_gpu:
            print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            print(
                f"WARNING: No GPU detected. Using smaller CPU model ({self.CPU_MODEL}). "
                "Answers will be slower but should load much faster."
            )
    

    def hugging_face_auth(self):
        '''
            Configure Hugging Face auth non-interactively for Streamlit.
            Avoids huggingface_hub.login(), which prompts for stdin and crashes in Streamlit.
        '''
        load_dotenv()

        token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or get_token()
        )
        if token:
            token = token.strip()

        if not token:
            print(
                "WARNING: No Hugging Face token found. "
                "Public models may still download; add HF_TOKEN to .env if downloads fail."
            )
            return

        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        print("Hugging Face token configured.")


    def ask_a_question(self, prompt="Hello there!"):
        '''
            formats the prompt as a chat message so the instruction-tuned model
            knows to respond rather than do raw text completion
        '''
        # wrap the prompt in the chat format the model was trained on
        messages = [{"role": "user", "content": prompt}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # getting input and prompt
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)

        # Streaming output — tokens are printed to the terminal as they are generated,
        # instead of waiting for the full response to be built in memory first.
        streamer = TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        # max_new_tokens caps the response length; streamer handles all printing internally.
        self.model.generate(**inputs, max_new_tokens=1000, streamer=streamer)
    
    def ask_a_question_from_pdf(self, pdf_path, prompt="tell me what is this pdf about"):
        '''
            this function allows the user to take a pdf and ask some questions about the pdf, 
            performing RAG operation
        '''
        # creating our PdfReader to work with the pdf text
        pdf_reader = PdfReader(pdf_path)
        pdf_paragraphs = pdf_reader.get_paragraphs()
        
        # embedding and indexing all chunks
        local_embedding = LocalEmbedding()
        local_embedding.build_index(pdf_paragraphs)

        # getting relevant sections of the pdf
        relevent_sections = local_embedding.get_context(prompt, 10)

        # crafting message
        full_prompt_for_rag = self.full_prompt_for_rag(relevent_sections=relevent_sections, question_prompt=prompt)
        messages = [{"role": "user", "content": full_prompt_for_rag}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # getting input and prompt
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)

        # Streaming output — tokens are printed to the terminal as they are generated,
        # instead of waiting for the full response to be built in memory first.
        streamer = TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        # max_new_tokens caps the response length; streamer handles all printing internally.
        self.model.generate(**inputs, max_new_tokens=1000, streamer=streamer)


    def ask_a_question_from_pdf_stream(self, pdf_path: str, prompt: str = "tell me what is this pdf about", local_embedding=None):
        '''
            Streaming variant of ask_a_question_from_pdf.
            Yields decoded text chunks via TextIteratorStreamer so callers (e.g. st.write_stream)
            can consume tokens in real time without blocking on stdout.

            Args:
                pdf_path:        Path to the PDF on disk.
                prompt:          User question string.
                local_embedding: Pre-built LocalEmbedding instance (already indexed).
                                 If None, builds the index from scratch.
            Yields:
                str chunks as the model generates them.
        '''
        if local_embedding is None:
            pdf_reader = PdfReader(pdf_path)
            pdf_paragraphs = pdf_reader.get_paragraphs()
            local_embedding = LocalEmbedding()
            local_embedding.build_index(pdf_paragraphs)

        relevant_sections = local_embedding.get_context(prompt, k=10)
        full_prompt = self.full_prompt_for_rag(
            relevent_sections=relevant_sections,
            question_prompt=prompt,
        )
        messages = [{"role": "user", "content": full_prompt}]
        formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)

        # TextIteratorStreamer stores tokens in a Queue instead of printing to stdout.
        # timeout=30 prevents blocking forever if the generation thread crashes.
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=30.0
        )

        # model.generate() is blocking — run it in a daemon thread so the main
        # thread can iterate the streamer queue without deadlocking.
        thread = Thread(
            target=self.model.generate,
            kwargs=dict(**inputs, max_new_tokens=1000, streamer=streamer),
            daemon=True,
        )
        thread.start()

        for chunk in streamer:
            yield chunk

        thread.join()


    def full_prompt_for_rag(self, relevent_sections, question_prompt):
        '''
            this is a prompt constructor that will put together the user question, the pdf relevant sections, and system prompt
        '''
        return f"""
            <|system|>
                You are an AI assistant. Answer the following question based *only* on the provided document text. 
                If the answer is not found in the document, say "The document does not contain information on this topic." Do not use any prior knowledge.

                Document Text:
                ---
                    {relevent_sections}
                ---
            <|end|>
            |user|>
                Question: {question_prompt}
            <|end|>
            <|assistant|>
                Answer:
    """


#new_ai_model = AiModel()
#new_ai_model.ask_a_question_from_pdf("./pdfs/2025-q1-earnings-transcript.pdf")
