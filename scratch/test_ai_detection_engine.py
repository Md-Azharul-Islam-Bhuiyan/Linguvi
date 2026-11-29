"""Benchmark AI Detection against real OpenAI paragraphs, human texts, and humanized texts."""

OPENAI_SAMPLE_1 = (
    "Artificial intelligence is rapidly transforming modern industries, playing a pivotal role in streamlining workflows and driving innovation. "
    "Furthermore, machine learning models delve into vast datasets, uncovering hidden patterns and providing valuable insights for decision-makers. "
    "By leveraging advanced algorithms, organizations can foster greater efficiency, scalability, and security, paving the way for a transformative digital future."
)

OPENAI_SAMPLE_2 = (
    "Photosynthesis is the fundamental biological process that allows plants to convert solar energy into chemical energy. "
    "It takes place primarily in the chloroplasts, where chlorophyll pigments absorb sunlight and initiate the light-dependent reactions. "
    "During this phase, water molecules are split to release oxygen, while ATP and NADPH are synthesized to power the Calvin cycle. "
    "Ultimately, this intricate biochemical pathway sustains terrestrial life by producing organic compounds and replenishing the atmospheric oxygen supply."
)

OPENAI_SAMPLE_3 = (
    "Climate change represents one of the most pressing challenges of our time, impacting ecosystems and communities across the globe. "
    "Rising global temperatures contribute to extreme weather events, sea-level rise, and biodiversity loss. "
    "To address this issue, it is essential to implement sustainable practices, reduce greenhouse gas emissions, and transition toward renewable energy sources. "
    "Moreover, international collaboration and policy frameworks play a crucial role in fostering long-term resilience and safeguarding the planet for future generations."
)

HUMAN_SAMPLE_1 = (
    "Honestly, we didn't expect the reaction to kick off so fast—the solution turned deep purple in under ten seconds. "
    "Frank scrambled to grab the thermometer while I frantically logged the temperature spike in our notebook (it jumped by almost 18 degrees Celsius). "
    "It was messy, chaotic, and completely contradicted what Dr. Vance wrote in Tuesday's protocol."
)

HUMANIZED_SAMPLE = (
    "Conformal prediction furnishes distribution-free finite-sample assurances for inferential deduction. "
    "In empirical practice, rigorous text canonicalization demands excising non-printable characters, projecting Cyrillic and Greek homoglyphs to ASCII equivalents—all while applying Unicode segmentation to counter adversarial bypass. "
    "The clinical trial appraised 1,500 participants with a 95% credibility boundary."
)

print("Test samples defined.")
