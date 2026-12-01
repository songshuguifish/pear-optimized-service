"""Exercise the PEAR HTTP contract using only Python's standard library."""
import argparse
import base64
import json
import os
import re
import struct
import urllib.request
import zlib

MODEL = "Qwen3.8-27B-PEAR"


def image(rgb):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    pixels = (b"\0" + bytes(rgb) * 128) * 128
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 128, 128, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return {"type": "image_url", "image_url": {"url": uri}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--images", type=int, default=64)
    args = parser.parse_args()
    if args.images < 4:
        parser.error("--images must be at least 4")
    headers = {"Content-Type": "application/json", "X-PEAR-Session": "pear-smoke"}
    if os.getenv("PEAR_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["PEAR_API_KEY"]

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(args.url.rstrip("/") + path, data=data, headers=headers)
        return urllib.request.urlopen(req, timeout=300)

    def post(path, **body):
        with request(path, {"model": MODEL, **body}) as result:
            return json.load(result)

    with request("/v1/models") as result:
        assert MODEL in {row["id"] for row in json.load(result)["data"]}
    probe = "1 + 1 ="
    ids = post("/tokenize", prompt=probe, add_special_tokens=False)["tokens"]
    if post("/detokenize", tokens=ids)["prompt"] != probe:
        raise RuntimeError("Tokenizer round trip failed")
    chat = [{"role": "user", "content": probe}]
    default = post("/tokenize", messages=chat)["tokens"]
    levels = [post("/tokenize", messages=chat, chat_template_kwargs={"reasoning_effort": level})["tokens"]
              for level in ("xhigh", "medium", "low")]
    if default != levels[0] or len({tuple(tokens) for tokens in levels}) != 3:
        raise RuntimeError("Unexpected PEAR reasoning template")
    params = {"max_tokens": 1, "temperature": 0, "ignore_eos": True}

    def first_token():
        result = post("/inference/v1/generate", token_ids=ids, sampling_params=params)
        return result["choices"][0]["token_ids"][0]

    first = first_token()
    params["logit_bias"] = {str(first): -1e9}
    if first_token() == first:
        raise RuntimeError("Hard token exclusion failed")

    colors = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0)}
    ordered = [image(rgb) for rgb in colors.values()]
    observations = []
    for count in dict.fromkeys([4, args.images]):
        if count == 4:
            expected = list(colors)
            messages = [{"role": "user", "content": [*ordered[:2], {"type": "text", "text": "Remember these two colors."}]},
                        {"role": "assistant", "content": "OK."},
                        {"role": "user", "content": [*ordered[2:], {"type": "text", "text":
                         "List the colors of all four images in conversation order. Reply with four English color names only."}]}]
        else:
            # Distinct RGB values keep the image hashes distinct in a long prompt.
            frames = [ordered[-1]] + [image((i % 256, (i // 256) % 256, 128)) for i in range(count-2)] + [ordered[0]]
            expected = ["yellow", "red"]
            question = "Give only the colors of the FIRST image and the LAST image, in order. Use two English color names."
            messages = [{"role": "user", "content": [*frames, {"type": "text", "text": question}]}]
        body = {"model": MODEL, "messages": messages,
                "stream": True, "stream_options": {"include_usage": True}, "temperature": 0,
                "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False}}
        parts, usage, finished = [], {}, False
        with request("/v1/chat/completions", body) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise RuntimeError("Expected an SSE response")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"])
                for choice in event["choices"]:
                    parts.append(choice["delta"].get("content") or "")
                usage = event.get("usage") or usage
        answer = "".join(parts)
        if not finished or re.findall(r"\b(?:red|green|blue|yellow)\b", answer.lower()) != expected:
            raise RuntimeError(f"{count}-image response: {answer!r}, completed={finished}")
        observations.append({"images": count, "answer": answer, "prompt_tokens": usage["prompt_tokens"]})
    if len(observations) > 1 and observations[-1]["prompt_tokens"] <= observations[0]["prompt_tokens"]:
        raise RuntimeError("Longer image prompt did not increase token usage")
    print(json.dumps({"tokenizer_roundtrip": True, "reasoning_templates": ["xhigh", "medium", "low"],
                      "raw_token_mask": True, "streaming": observations}, indent=2))


if __name__ == "__main__":
    main()
