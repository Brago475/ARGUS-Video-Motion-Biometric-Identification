"""Short plain-language note under a chart: what it shows and what it tells us."""


def note(nb, shows: str, takeaway: str):
    nb.markdown(f"**What it shows:** {shows}  \n**Takeaway:** {takeaway}")