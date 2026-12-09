def relevant_flags(files,relevant_flags):
    """
    Check if a flag is relevant based on the provided relevant flags.

    Args:
        flag (str): The flag to check.
        relevant_flags (list): A list of relevant flags.
    """
    seen,flags=set(),[]
    for f in files:
        if f in relevant_flags and f not in seen:
            flags.append(1)
            seen.add(f)
        else:
            flags.append(0)
    return flags

def hit_at_k(flags):
    return 1.0 if any(flags) else 0.0

def recall_at_k(flags,n_relevant):
    return (sum(flags) / n_relevant)

def reciprocal_rank(flags):
    for i, flag in enumerate(flags):
        if flag:
            return 1.0 / (i + 1)
    return 0.0

def average_precision(flags,n_relevant):
    if n_relevant == 0:
        return 0.0
    precisions = []
    relevant_count = 0
    for i, flag in enumerate(flags):
        if flag:
            relevant_count += 1
            precisions.append(relevant_count / (i + 1))
    return sum(precisions) / n_relevant