"""
NURC Cluster service using vLLM directly.

Note: vLLM is imported lazily to avoid import errors on systems without CUDA (e.g., macOS).
Supports vision-language models via llm.chat() with structured messages.
"""
import base64
from io import BytesIO
from typing import List, Tuple, Optional, Any

from ..base_llm_service import BaseLLMService
from ..llm_model import LLMModel
from ..llm_config import LLMConfig
from ...utils.logger import get_logger

logger = get_logger(__name__)


def _image_to_url(image) -> str:
    """Convert image to URL string. Handles PIL Images and existing URLs."""
    # Already a string URL - return as-is
    if isinstance(image, str):
        return image
    
    # PIL Image - convert to base64 data URL
    buffered = BytesIO()
    fmt = "PNG" if image.mode == "RGBA" else "JPEG"
    image.save(buffered, format=fmt)
    img_bytes = buffered.getvalue()
    b64 = base64.b64encode(img_bytes).decode("utf-8")
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


class NURCClusterService(BaseLLMService):
    """Service for models running on NURC cluster via vLLM.
    
    Supports both text-only and vision-language models.
    Uses llm.chat() with structured messages for automatic image handling.
    """
    
    def __init__(self, model: LLMModel, config: LLMConfig = None, **kwargs):
        # Lazy import vLLM to avoid import errors on systems without CUDA
        try:
            from vllm import LLM, SamplingParams
        except ImportError as e:
            raise ImportError(
                "vLLM is required for NURCClusterService but not installed. "
                "This is expected on macOS. Run cluster tasks on the HPC cluster instead."
            ) from e
        
        self.model = model
        self.config = config or LLMConfig()
        self.temperature = kwargs.get('temperature', self.config.temperature)
        self.max_tokens = kwargs.get('max_tokens', self.config.max_tokens)

        vllm_kwargs = {
            "model": self.model.model_id,
        }
        
        if self.config.max_model_len:
            vllm_kwargs["max_model_len"] = self.config.max_model_len
        if self.config.gpu_memory_utilization:
            vllm_kwargs["gpu_memory_utilization"] = self.config.gpu_memory_utilization
        if self.config.quantization:
            vllm_kwargs["quantization"] = self.config.quantization
        if self.config.dtype:
            vllm_kwargs["dtype"] = self.config.dtype
        
        logger.info(f"Initializing vLLM: {vllm_kwargs}")
        self.cleanup()
        self.llm = LLM(**vllm_kwargs)
        self.SamplingParams = SamplingParams
        logger.info(f"vLLM initialized: {self.model.model_id}")
    
    def cleanup(self):
        """
        Clean up vLLM resources and free GPU memory.
        
        Called before vLLM initialization to clear any lingering GPU memory,
        and can be called manually when done with the service.
        """
        import gc
        
        # Delete self.llm if it exists
        if hasattr(self, 'llm') and self.llm is not None:
            del self.llm
            self.llm = None
        
        # Always run garbage collection and clear CUDA cache
        gc.collect()
        
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass

    def batch_generate(
        self,
        prompts: List[Tuple[str, str]],
        system_message: Optional[str] = None,
        **kwargs
    ) -> List[Tuple[str, str]]:
        """Generate responses for text-only prompts."""
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        prompt_ids = []
        prompt_texts = []
        for prompt_id, prompt_text in prompts:
            if system_message:
                prompt_texts.append(f"{system_message}\n\n{prompt_text}")
            else:
                prompt_texts.append(prompt_text)
            prompt_ids.append(prompt_id)
        
        params = self.SamplingParams(temperature=temperature, max_tokens=max_tokens)
        logger.info(f"Generating {len(prompt_texts)} responses...")
        outputs = self.llm.generate(prompt_texts, params)
        
        results = []
        for prompt_id, output in zip(prompt_ids, outputs):
            text = output.outputs[0].text if output.outputs else ""
            results.append((prompt_id, text))
        
        return results
    
    def batch_chat(
        self,
        conversations: List[Tuple[str, List[Tuple[str, Optional[Any]]]]],
        **kwargs
    ) -> List[Tuple[str, str]]:
        """
        Process conversations with optional image support using llm.chat().
        
        Args:
            conversations: List of (conv_id, messages) where messages is a list of
                          (text, images) tuples. Images can be PIL.Image objects, 
                          URL strings, or None.
        
        Uses vLLM's chat() method with OpenAI-style structured messages.
        PIL Images are converted to base64 data URLs; URL strings are passed as-is.
        This works for all vision models (LLaVA, Pixtral, etc.) without model-specific placeholders.
        """
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        conv_ids = []
        chat_messages_list = []
        num_with_images = 0
        
        for conv_id, messages in conversations:
            # Build content list for the user message
            content = []
            
            for msg in messages:
                text = msg[0]
                images = msg[1] if len(msg) > 1 else None
                
                # Add images first (if any)
                if images is not None:
                    img_list = images if isinstance(images, list) else [images]
                    for img in img_list:
                        url = _image_to_url(img)  # Handles both PIL Images and URL strings
                        content.append({
                            "type": "image_url",
                            "image_url": {"url": url}
                        })
                
                # Add text
                if text:
                    content.append({"type": "text", "text": text})
            
            # Build chat message in OpenAI format
            chat_messages = [{"role": "user", "content": content}]
            
            conv_ids.append(conv_id)
            chat_messages_list.append(chat_messages)
            
            # Count conversations with images
            if any(c.get("type") == "image_url" for c in content):
                num_with_images += 1
        
        logger.info(f"Generating {len(chat_messages_list)} responses ({num_with_images} with images) via chat()...")
        
        params = self.SamplingParams(temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.chat(chat_messages_list, sampling_params=params)
        
        results = []
        for conv_id, output in zip(conv_ids, outputs):
            text = output.outputs[0].text if output.outputs else ""
            results.append((conv_id, text))
        
        return results
