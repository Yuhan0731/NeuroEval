import numpy as np


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    """Convert logits into probabilities with temperature scaling."""

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    logits = np.asarray(logits, dtype=float)

    # Subtract the maximum for numerical stability
    scaled_logits = (logits - np.max(logits)) / temperature

    exp_logits = np.exp(scaled_logits)

    return exp_logits / np.sum(exp_logits)


def main():
    tokens = ["memory", "learning", "spatial", "cognitive", "emotion"]
    logits = [3.0, 2.0, 1.4, 0.6, 0.0]

    for temperature in [0.01, 0.5, 1.0, 100.0]:

        probabilities = softmax(logits, temperature)

        print(f"\nTemperature: {temperature}")

        for token, probability in zip(tokens, probabilities):
            print(f"{token:12s}: {probability:.2%}")


if __name__ == "__main__":
    main()
