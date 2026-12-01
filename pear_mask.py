"""PEAR hard token exclusions for vLLM 0.34's speculative sampling API."""
from functools import wraps


class PearTokenMask:
    def __init__(self, app):
        self.app = app
        self.serving = None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/inference/v1/generate":
            serving = scope["app"].state.serving_tokens
            if self.serving is not serving:
                native = serving.serve_tokens

                @wraps(native)
                async def generate(request, raw_request=None):
                    params = request.sampling_params
                    bias = params.logit_bias
                    if (bias and len(bias) <= 256 and not params.bad_words
                            and not params.bad_words_token_ids
                            and all(v == -1e9 and 0 <= int(k) < 248320 for k, v in bias.items())):
                        params._bad_words_token_ids = [[int(k)] for k in bias]
                        params.logit_bias = None
                    return await native(request, raw_request)

                serving.serve_tokens = generate
                self.serving = serving
        return await self.app(scope, receive, send)
