"""Write an immutable local input file."""
def write_identical(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != contents:
            raise ValueError(f'Cannot resume changed input: {path}')
        return
    path.write_text(contents)
