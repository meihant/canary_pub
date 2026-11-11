"""Original Stratos-to-Qwen formatting adapter."""

def messages(row):
    """Adapt formatting only; preserve all reasoning and solution text."""
    result = []
    for turn in row['conversations']:
        role = {'human': 'user', 'gpt': 'assistant'}.get(turn['from'], turn['from'])
        text = turn['value']
        if role == 'assistant':
            text = (text.replace('<|begin_of_thought|>', '<think>')
                    .replace('<|end_of_thought|>', '</think>')
                    .replace('<|begin_of_solution|>', '').replace('<|end_of_solution|>', ''))
        assert role in ('user', 'assistant') and text.strip()
        result.append(dict(role=role, content=text))
    assert result[0]['role'] == 'user' and result[-1]['role'] == 'assistant'
    # The source system is formatting boilerplate for the replaced delimiters.
    # Omit it to match Qwen's user-only evaluation template.
    return result
