CONFIGURATIONS = {
    "llm_only": {
        "tools": False,
        "rag": False,
        "skills": False
    },
    "tools_only": {
        "tools": True,
        "rag": False,
        "skills": False
    },
    "tools_rag": {
        "tools": True,
        "rag": True,
        "skills": False
    },
    "tools_rag_skills": {
        "tools": True,
        "rag": True,
        "skills": True
    }
}


def get_config(name):

    if name not in CONFIGURATIONS:

        raise ValueError(
            f"Unknown configuration: {name}"
        )

    return CONFIGURATIONS[name].copy()


def get_allowed_tools(config):

    allowed = []

    if config["tools"]:

        allowed.extend([
            "analyze_ltp",
            "perform_t_test",
            "list_datasets"
        ])

    if config["rag"]:

        allowed.append("search_knowledge")

    if config["skills"]:

        allowed.append("load_skill")

    return allowed
