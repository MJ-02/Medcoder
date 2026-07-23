We are building medcoder, an LLM powered platform that expertly extracts diagnosis' from medical notes written by doctors and for each diagnosis assigns an ICD-10 code.

Technical implementation:
Medical Note either passed as CLI arg or text file. Notes go through LLMNoteExtractor and return a list of diagnosis', for each diagnosis the evidence is also included from the text 

e.g. "Patient is male 24 years old and has exprienced an injury fracture consistent with a colles fracture particulary in the right forearm and is good health otherwise" -> extracted diagnosises: "Colles fracture on right forearm", evidence: "has exprienced an injury fracture consistent with a colles fracture particulary in the right forearm "

Notes can have multiple diagnosis, LLM must also pay attention to negations e.g. "Shows no signs of pnuemuea" should not generate an diagnosis.

Tree traversal: 
Each diagnosis passes by LLM code matching where LLM starts by choosing the top 3 best matched categories of codes.
Confidence of LLMs choice will be decided by its logprobs
Starting with the best match: choose top 3 details under the category and so on until we reach the best confidence leaf node.

Model must not make any assumptions not present in medical notes, if an ambiguity arises Model must not continue travesal and return the code reached so far with a warning message asking for more details or intervention e.g "Patient suffers from colles fracture on radius" model must not assume left or right radius if not mentioned if the next step in the traversal is about it.

LLM must be called from OpenAI client and response API NOT completions API
Use reasoning effort low, logprobs true, temp 0.1

Each step must be auditable with a clear trail logging each LLM prompt, request params, response, and logprobs logged

Output: A json file with the note, extracted diagnosises with evidence, top 3 codes and warning messages, and hash for integrety checks.

project structure:
main.py # cli
pipeline.py # the entire pipeline
utils/ #utils like openai client, logger etc...
examples/ #example notes varying in length and complexity
output/ # cli output
...