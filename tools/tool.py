class Tool:
    """A callable the LLM can invoke, described in OpenAI function-calling schema.

    `parameters` is a JSON Schema dict describing the callback's arguments;
    `callback` is the plain Python function actually run when the model
    requests this tool by name.
    """

    def __init__(
        self,
        name,
        description,
        parameters,
        callback
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.callback = callback
