import os
import time
import json
import urllib.request
import urllib.error
from types import SimpleNamespace

from dotenv import load_dotenv
from google import genai

try:
    from groq import Groq
except ImportError:
    Groq = None


load_dotenv()


class GeminiGroqManager:

    def __init__(self):

        # ========================================================
        # GEMINI KEYS
        # ========================================================

        self.gemini_keys = self._load_gemini_keys()

        self.gemini_model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.6-flash",
        )

        # ========================================================
        # GROQ
        # ========================================================

        self.groq_key = os.getenv(
            "GROQ_API_KEY"
        )

        self.groq_model = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-120b",
        )

        # ========================================================
        # OPENROUTER
        # ========================================================

        self.openrouter_key = os.getenv(
            "OPENROUTER_API_KEY"
        )

        self.openrouter_model = os.getenv(
            "OPENROUTER_MODEL",
            "openrouter/free",
        )

        # ========================================================
        # CREATE GEMINI CLIENTS
        # ========================================================

        self.gemini_clients = [
            genai.Client(
                api_key=key
            )
            for key in self.gemini_keys
        ]

        # ========================================================
        # CREATE GROQ CLIENT
        # ========================================================

        self.groq_client = None

        if self.groq_key:

            if Groq is None:

                raise RuntimeError(
                    "Groq package is not installed.\n"
                    "Run:\n"
                    "pip3 install groq"
                )

            self.groq_client = Groq(
                api_key=self.groq_key
            )

        # ========================================================
        # STATUS
        # ========================================================

        print(
            "\nLLM Manager initialized:"
        )

        print(
            f"  Gemini keys: "
            f"{len(self.gemini_clients)}"
        )

        print(
            "  Groq: "
            + (
                "AVAILABLE"
                if self.groq_client
                else "NOT CONFIGURED"
            )
        )

        print(
            f"  Gemini model: "
            f"{self.gemini_model}"
        )

        print(
            f"  Groq model: "
            f"{self.groq_model}"
        )

        if (
            not self.gemini_clients
            and not self.groq_client
        ):

            raise RuntimeError(
                "No LLM API keys configured.\n"
                "Add Gemini and/or Groq API keys "
                "to your .env file."
            )

    # ============================================================
    # LOAD GEMINI KEYS
    # ============================================================

    @staticmethod
    def _load_gemini_keys():

        keys = []

        # GEMINI_API_KEY_1
        # GEMINI_API_KEY_2
        # GEMINI_API_KEY_3
        # ...

        for index in range(1, 20):

            key = os.getenv(
                f"GEMINI_API_KEY_{index}"
            )

            if key:

                key = key.strip()

                if key:

                    keys.append(
                        key
                    )

        # Backward compatibility:
        # GEMINI_API_KEY

        old_key = os.getenv(
            "GEMINI_API_KEY"
        )

        if old_key:

            old_key = old_key.strip()

            if (
                old_key
                and old_key not in keys
            ):

                keys.append(
                    old_key
                )

        return keys

    # ============================================================
    # ERROR DETECTION
    # ============================================================

    @staticmethod
    def is_quota_error(error):

        message = str(
            error
        ).upper()

        indicators = [
            "429",
            "RESOURCE_EXHAUSTED",
            "QUOTA",
            "RATE LIMIT",
            "TOO MANY REQUESTS",
        ]

        return any(
            item in message
            for item in indicators
        )

    @staticmethod
    def is_temporary_error(error):

        message = str(
            error
        ).upper()

        indicators = [
            "500",
            "502",
            "503",
            "504",
            "UNAVAILABLE",
            "INTERNAL",
            "TIMEOUT",
            "DEADLINE",
            "SERVICE UNAVAILABLE",
        ]

        return any(
            item in message
            for item in indicators
        )

    # ============================================================
    # GEMINI REQUEST
    # ============================================================

    def _try_gemini(
        self,
        contents
    ):

        last_error = None

        total = len(
            self.gemini_clients
        )

        for index, client in enumerate(
            self.gemini_clients
        ):

            key_number = index + 1

            print(
                "\n"
                + "-" * 70
            )

            print(
                f"Gemini request "
                f"using key "
                f"{key_number}/{total}"
            )

            print(
                "-" * 70
            )

            try:

                response = (
                    client.models.generate_content(
                        model=self.gemini_model,
                        contents=contents,
                    )
                )

                print(
                    f"Gemini request "
                    f"succeeded with key "
                    f"{key_number}."
                )

                return response

            except Exception as error:

                last_error = error

                print(
                    "\nGemini request failed:"
                )

                print(
                    error
                )

                # ------------------------------------------------
                # QUOTA / RATE LIMIT
                # ------------------------------------------------

                if self.is_quota_error(
                    error
                ):

                    print(
                        "\nQuota/rate-limit "
                        "error detected."
                    )

                    print(
                        "Trying the next "
                        "Gemini key..."
                    )

                    continue

                # ------------------------------------------------
                # TEMPORARY 5XX
                # ------------------------------------------------

                if self.is_temporary_error(
                    error
                ):

                    print(
                        "\nTemporary Gemini "
                        "error."
                    )

                    print(
                        "Retrying this key "
                        "in 5 seconds..."
                    )

                    time.sleep(
                        5
                    )

                    try:

                        response = (
                            client.models.generate_content(
                                model=self.gemini_model,
                                contents=contents,
                            )
                        )

                        print(
                            f"Gemini request "
                            f"succeeded with key "
                            f"{key_number} "
                            f"after retry."
                        )

                        return response

                    except Exception as retry_error:

                        last_error = (
                            retry_error
                        )

                        print(
                            "\nGemini retry "
                            "failed:"
                        )

                        print(
                            retry_error
                        )

                        print(
                            "Trying the next "
                            "Gemini key..."
                        )

                        continue

                # ------------------------------------------------
                # OTHER ERROR
                # ------------------------------------------------

                print(
                    "Trying the next "
                    "Gemini key..."
                )

        if last_error:

            raise last_error

        raise RuntimeError(
            "No Gemini API keys "
            "are available."
        )

    # ============================================================
    # GROQ REQUEST
    # ============================================================

    def _try_groq(
        self,
        contents
    ):

        if not self.groq_client:

            raise RuntimeError(
                "GROQ_API_KEY is not configured."
            )

        print(
            "\n"
            + "=" * 70
        )

        print(
            "FALLBACK: SWITCHING TO GROQ"
        )

        print(
            "=" * 70
        )

        print(
            f"Groq model: "
            f"{self.groq_model}"
        )

        try:

            completion = (
                self.groq_client
                .chat
                .completions
                .create(
                    model=self.groq_model,
                    messages=[
                        {
                            "role": "user",
                            "content": contents,
                        }
                    ],
                )
            )

            text = (
                completion
                .choices[0]
                .message
                .content
            )

            if not text:

                raise RuntimeError(
                    "Groq returned "
                    "an empty response."
                )

            print(
                "\nGroq request succeeded."
            )

            # Make Groq look like the Gemini
            # response object expected by
            # your existing agents.

            return SimpleNamespace(
                text=text
            )

        except Exception as error:

            print(
                "\nGroq request failed:"
            )

            print(
                error
            )

            raise

    # ============================================================
    # OPENROUTER REQUEST
    # ============================================================

    def _try_openrouter(
        self,
        contents
    ):
        if not self.openrouter_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not configured."
            )

        print(
            "\n"
            + "=" * 70
        )

        print(
            "FALLBACK: SWITCHING TO OPENROUTER"
        )

        print(
            "=" * 70
        )

        print(
            f"OpenRouter model: "
            f"{self.openrouter_model}"
        )

        payload = {
            "model": self.openrouter_model,
            "messages": [
                {
                    "role": "user",
                    "content": contents,
                }
            ],
        }

        data = json.dumps(
            payload
        ).encode("utf-8")

        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=data,
            method="POST",
            headers={
                "Authorization": (
                    f"Bearer {self.openrouter_key}"
                ),
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost",
                "X-Title": (
                    "Multi-Agent Academic Literature Survey"
                ),
            },
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=120,
            ) as response:

                raw = response.read().decode(
                    "utf-8"
                )

            result = json.loads(raw)

            choices = result.get(
                "choices",
                []
            )

            if not choices:
                raise RuntimeError(
                    "OpenRouter returned no choices."
                )

            message = choices[0].get(
                "message",
                {}
            )

            response_text = message.get(
                "content"
            )

            if not response_text:
                raise RuntimeError(
                    "OpenRouter returned an empty response."
                )

            print(
                "\nOpenRouter request succeeded."
            )

            return SimpleNamespace(
                text=response_text
            )

        except urllib.error.HTTPError as error:
            body = error.read().decode(
                "utf-8",
                errors="replace",
            )

            print(
                "\nOpenRouter request failed:"
            )

            print(
                f"HTTP {error.code}: {body}"
            )

            raise RuntimeError(
                f"OpenRouter HTTP {error.code}: "
                f"{body}"
            ) from error

        except Exception as error:
            print(
                "\nOpenRouter request failed:"
            )

            print(
                error
            )

            raise

    # ============================================================
    # MAIN GENERATION METHOD
    # ============================================================

    def generate_content(
        self,
        contents,
        **kwargs
    ):

        gemini_error = None

        # ========================================================
        # FIRST: TRY GEMINI
        # ========================================================

        if self.gemini_clients:

            try:

                return self._try_gemini(
                    contents
                )

            except Exception as error:

                gemini_error = error

                print(
                    "\n"
                    + "=" * 70
                )

                print(
                    "ALL GEMINI KEYS FAILED"
                )

                print(
                    "=" * 70
                )

                print(
                    "Gemini failed for "
                    "this request."
                )

                # Do NOT stop here.
                # Continue to Groq.

        # ========================================================
        # ========================================================
        # SECOND: TRY GROQ
        # ========================================================

        groq_error = None

        if self.groq_client:
            print(
                "\nAttempting Groq fallback..."
            )

            try:
                return self._try_groq(
                    contents
                )

            except Exception as error:
                groq_error = error

                print(
                    "\nGroq fallback failed."
                )

                print(
                    "Continuing to OpenRouter..."
                )

        # ========================================================
        # THIRD: TRY OPENROUTER
        # ========================================================

        if self.openrouter_key:
            print(
                "\nAttempting OpenRouter fallback..."
            )

            try:
                return self._try_openrouter(
                    contents
                )

            except Exception as openrouter_error:
                raise RuntimeError(
                    "\nAll LLM providers failed.\n\n"
                    "Gemini error:\n"
                    f"{gemini_error}\n\n"
                    "Groq error:\n"
                    f"{groq_error}\n\n"
                    "OpenRouter error:\n"
                    f"{openrouter_error}"
                ) from openrouter_error

        # ========================================================
        # NOTHING AVAILABLE
        # ========================================================

        raise RuntimeError(
            "\nAll configured Gemini "
            "API keys failed, and "
            "GROQ_API_KEY is not configured."
        )


# ================================================================
# SINGLE SHARED MANAGER
# ================================================================

_manager = None


def get_gemini_manager():

    global _manager

    if _manager is None:

        _manager = (
            GeminiGroqManager()
        )

    return _manager
