"""Simple spam message detector based on keywords.

Concepts: string methods (lower), loops, lists, membership checks.
If the message contains any spam keyword, it is reported as spam.
"""

SPAM_KEYWORDS = [
    "claim",
    "task",
    "win",
    "surprise",
    "prize",
    "free",
    "winner",
    "cash",
    "click",
]
SAMPLE_MESSAGE = "Congratulations! You are a winner, claim your free prize now!"


def main():
    try:
        message = input("Enter your Message: ").strip()
    except EOFError:
        message = ""
    if not message:
        message = SAMPLE_MESSAGE
        print("Using sample message:", message)

    message_lower = message.lower()

    found_keywords = []
    for keyword in SPAM_KEYWORDS:
        if keyword in message_lower:
            found_keywords.append(keyword)

    if found_keywords:
        print("Spam Message.")
        print("Spam keywords found:", found_keywords)
    else:
        print("Not Spam.")


if __name__ == "__main__":
    main()
