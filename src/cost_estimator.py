PRICING_DATE = "2026-12-24"

PRICING = {
    "gpt-5.4-nano": {
        "input": 0.20,
        "cached_input": 0.02,
        "output": 1.25
    },
    "gpt-5.4-mini": {
        "input": 0.75,
        "cached_input": 0.075,
        "output": 4.50
    },
    "gpt-5.4": {
        "input": 2.50,
        "cached_input": 0.25,
        "output": 15.00
    }
}


def resolve_pricing_model(model):

    for name in sorted(
        PRICING, key=len, reverse=True
    ):

        if model == name or model.startswith(
            name + "-"
        ):
            return name

    raise ValueError(
        f"No pricing available for {model}"
    )


def estimate_cost(
    model,
    input_tokens,
    output_tokens,
    cached_input_tokens=None
):

    pricing_model = resolve_pricing_model(model)

    prices = PRICING[pricing_model]

    cache_known = cached_input_tokens is not None

    cached = (
        cached_input_tokens
        if cache_known
        else 0
    )

    if not 0 <= cached <= input_tokens:
        raise ValueError("Invalid cached token count.")

    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")

    uncached = input_tokens - cached

    input_cost = (
        uncached * prices["input"] / 1_000_000
    )

    cached_cost = (
        cached * prices["cached_input"] / 1_000_000
    )

    output_cost = (
        output_tokens * prices["output"] / 1_000_000
    )

    return {
        "pricing_model": pricing_model,
        "pricing_date": PRICING_DATE,
        "cache_usage_known": cache_known,
        "input_cost_usd": input_cost,
        "cached_cost_usd": cached_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": (
            input_cost
            + cached_cost
            + output_cost
        ),
        "cost_basis": (
            "standard_rate_with_cache"
            if cache_known
            else "uncached_standard_rate"
        )
    }
