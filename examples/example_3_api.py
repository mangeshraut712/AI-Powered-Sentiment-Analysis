"""
Example 3: API Integration
Demonstrates using the REST API
"""

import sys

import requests

# API base URL
BASE_URL = "http://localhost:5001"
TIMEOUT = 10


def parse_json(response):
    """Return the decoded JSON body, or None if the body is not JSON."""
    try:
        return response.json()
    except ValueError:
        return None


def analyze(text):
    """POST /api/analyze and return the parsed JSON object, or None on an error response."""
    response = requests.post(f"{BASE_URL}/api/analyze", json={"text": text}, timeout=TIMEOUT)
    payload = parse_json(response)
    if response.status_code != 200:
        if isinstance(payload, dict):
            message = payload.get("error", "unknown error")
        else:
            message = response.text.strip()[:200] or "unknown error"
        print(f"❌ Error {response.status_code}: {message}\n")
        return None
    if not isinstance(payload, dict):
        print("❌ /api/analyze did not return a JSON object\n")
        return None
    return payload


def sentiment_line(result):
    emoji = {"positive": "😊", "negative": "😞"}.get(result["sentiment"].lower(), "😐")
    return f"{emoji} {result['sentiment'].upper()} ({result['sentiment_confidence']:.1%} confidence)"


def run_demo():
    # Example 1: Single text analysis
    print("1️⃣  Single Text Analysis")
    print("-" * 60)

    text = "This product is absolutely amazing! Best purchase ever!"
    result = analyze(text)
    success = result is not None
    if success:
        print(f"Text: {text}")
        print(f"Sentiment: {sentiment_line(result)}")
        print(f"Emotion: {result['emotion']} ({result['emotion_confidence']:.1%} confidence)")
        print("✅ Success!\n")

    # Example 2: Several texts, one request each (the API has no batch endpoint)
    print("2️⃣  Multiple Texts")
    print("-" * 60)

    texts = [
        "Excellent service and great quality!",
        "Terrible experience. Very disappointed.",
        "Amazing product! Highly recommend!",
    ]
    for i, item in enumerate(texts, 1):
        result = analyze(item)
        if result is None:
            success = False
            continue
        print(f"{i}. {sentiment_line(result)}")
        print(f"   {item}\n")

    # Example 3: Model statistics
    print("3️⃣  Model Statistics")
    print("-" * 60)

    response = requests.get(f"{BASE_URL}/api/stats", timeout=TIMEOUT)
    if response.status_code != 200:
        print(f"❌ Error: {response.status_code}\n")
        return False
    stats = parse_json(response)
    if not isinstance(stats, dict):
        print("❌ /api/stats did not return a JSON object\n")
        return False
    binary = stats.get("binary")
    if binary is None:
        print("No trained binary model is loaded.")
        print("Train one first: python cli.py train --train-dir ./train\n")
    else:
        print(f"Positive Documents: {binary['positive_docs']:,}")
        print(f"Negative Documents: {binary['negative_docs']:,}")
        print(f"Total Words: {binary['total_words']:,}")
        features = binary.get("top_features", {})
        # top_features lists are [word, count] pairs
        print("\nTop 5 Positive Words:")
        for word, count in features.get("positive", [])[:5]:
            print(f"  • {word}: {count:,}")
        print("\nTop 5 Negative Words:")
        for word, count in features.get("negative", [])[:5]:
            print(f"  • {word}: {count:,}")
        print("\n✅ Success!\n")

    return success


def main():
    print("🌐 Sentiment Analysis API Demo")
    print("=" * 60 + "\n")
    try:
        if not run_demo():
            return 1
    except requests.exceptions.RequestException as exc:
        print(f"❌ Could not reach the API at {BASE_URL} ({type(exc).__name__}).")
        print("Start it first: python src/app.py")
        return 1
    print("=" * 60)
    print("🎉 API Demo Complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
