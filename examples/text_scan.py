"""Standalone ASCII/Unicode text & byte scanning script runnable via:
    pyblitz run examples/text_scan.py
"""


def count_ascii_words(text: str) -> int:
    count = 0
    in_word = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == " " or ch == "\n" or ch == "\t":
            in_word = 0
        else:
            if in_word == 0:
                count += 1
                in_word = 1
        i += 1
    return count


def count_csv_delimiters(data: bytes) -> int:
    count = 0
    for b in data:
        if b == 44 or b == 10:
            count += 1
    return count


def main():
    chunk = "alpha beta gamma\tdelta\nepsilon zeta eta theta\n" * 4000
    raw = chunk.encode("ascii")
    w_ascii = count_ascii_words(chunk)
    # Non-ASCII Unicode trap: safely deopts to Tier 1/0!
    w_unicode = count_ascii_words("café naïve 🚀 world")
    delims = count_csv_delimiters(raw)
    return (w_ascii, w_unicode, delims)


if __name__ == "__main__":
    print("Scan results:", main())
