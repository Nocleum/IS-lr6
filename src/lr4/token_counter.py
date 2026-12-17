from __future__ import annotations
import json

class ContextLimitError(RuntimeError):
    pass

class PromptTokenCounter:
    def __init__(self, tokenizer_name: str, strict: bool = True, revision: str | None = None):
        self.tokenizer_name = tokenizer_name
        self.revision = revision
        self.strict = strict
        self.tokenizer = None
        self.load_error = None
        try:
            from transformers import AutoTokenizer
            kwargs = {"trust_remote_code": True}
            if revision:
                kwargs["revision"] = revision
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, **kwargs)
        except Exception as e:
            self.load_error = repr(e)
            if strict:
                raise RuntimeError(
                    "Не удалось загрузить токенизатор модели для точной проверки контекста. "
                    "Проверьте tokenizer в configs/agent.yaml и доступ к локальному HF cache."
                ) from e

    def count(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[int, str]:
        if self.tokenizer is not None:
            try:
                ids = self.tokenizer.apply_chat_template(
                    messages, tools=tools, tokenize=True, add_generation_prompt=True
                )

                if hasattr(ids, "input_ids"):
                    ids = ids["input_ids"]

                if hasattr(ids, "tolist"):
                    ids = ids.tolist()

                if ids and isinstance(ids[0], list):
                    ids = ids[0]

                return len(ids), "tokenizer.apply_chat_template"
            except Exception as template_error:
                if self.strict and tools:
                    raise ContextLimitError(
                        "Токенизатор не смог точно отрендерить prompt с tools; строгая проверка контекста остановлена. "
                        f"Причина: {template_error}"
                    ) from template_error
                try:
                    rendered = self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    payload = rendered + ("\nTOOLS\n" + json.dumps(tools, ensure_ascii=False) if tools else "")
                    return len(self.tokenizer.encode(payload, add_special_tokens=False)), "tokenizer-render-plus-tools-json"
                except Exception as e:
                    if self.strict:
                        raise ContextLimitError(f"Токенизатор не смог посчитать chat prompt: {e}") from e
        if self.strict:
            raise ContextLimitError("Нет надёжного токенизатора для проверки max_context_tokens.")
        payload = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)
        return max(1, (len(payload) + 2) // 3), "rough_char_estimate"
