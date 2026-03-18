from abc import ABC, abstractmethod

from litellm import completion as litellm_completion


class BaseLLM(ABC):
    """Base class for all target LLM."""

    @abstractmethod
    def completion(self, messages: list[dict], system_message: str | None = None, **kwargs) -> str:
        pass


class LLM_API(BaseLLM):
    """Class for models using LiteLLM API."""

    def __init__(self, model_name: str):      
        self.model_name = model_name

    def completion(self, messages: list[dict], system_message: str | None = None, **kwargs) -> str:
        """
        Generate completion using liteLLM.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content' keys
            system_message: Optional system message to prepend
            
        Returns:
            String response from the model
        """
        if system_message is not None:
            messages.insert(0, {"role": "system", "content": system_message})

        completion = litellm_completion(
            model=self.model_name,
            messages=messages,
            **kwargs
        )
        
        return completion.choices[0].message.content


class LLM:
    """Factory class for creating LLM instances."""
    
    @staticmethod
    def create(model_name: str) -> BaseLLM:
        """Create appropriate LLM instance based on model name."""
        
        return LLM_API(model_name)

def load_llms(llms: str | list[str]) -> LLM | list[LLM]:
    """ Takes llm name, or list of llm names, returns llm objects."""

    if isinstance(llms, str):
        return LLM.create(llms)

    elif isinstance(llms, list):
        return [LLM.create(llm) for llm in llms]

    else:
        raise ValueError("llms should be either str or list of str")