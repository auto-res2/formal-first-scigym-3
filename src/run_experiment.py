"""実験の入口。用意された問題を、名前の順に、1 つずつ通す。設定値は、ここで決めて、各工程の関数に渡す。

LLM の API は、同時に 1 つだけ呼ぶ（推論サーバーのリクエストの同時処理数は 1）。"""
import ctypes
import sysconfig
from pathlib import Path

# uv が入れた Python では、libroadrunner が libpython を見つけられないので、SciGym を読み込む前に、先に読み込む
libpython = Path(sysconfig.get_config_var("LIBDIR") or "") / f"libpython{sysconfig.get_python_version()}.so.1.0"
if libpython.exists():
    ctypes.CDLL(str(libpython), mode=ctypes.RTLD_GLOBAL)

import scigym_once  # noqa: E402

INPUT_FOLDER, FILE_NAME, ANSWER_FOLDER = "data/inputs", "partial.xml", "data/answers"
PROMPT_FOLDER, RESPONSE_FOLDER = "results/prompts", "results/responses"
SUBMISSION_FOLDER, SCORE_FOLDER, OUTPUT_FILE = "results/submissions", "results/scores", "results/metrics.json"
PLACEHOLDER = "{partial_model}"
TEMPLATE = """The following SBML model is incomplete: reactions were removed from a biological system.
Propose the missing reactions, with kinetic laws, using only the species, compartments, and parameters already defined in the model
(you may define local parameters inside a kinetic law).

Answer with one SBML <listOfReactions> element, in the same SBML level and version as the model, inside a single ```xml code block.
Every reaction needs the attributes id, reversible and fast, a <listOfReactants> and/or a <listOfProducts>
whose <speciesReference> elements name species of the model, and a <kineticLaw> with a MathML <math> element.
Example of the answer format, for another model with species A and B and parameter k0:

```xml
<listOfReactions>
<reaction id="r0" reversible="false" fast="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k0</ci><ci>A</ci></apply></math></kineticLaw></reaction>
</listOfReactions>
```

```xml
{partial_model}
```"""
BLOCK_PATTERN = r"(?s)```xml\s*\n(.*?)```"
ELEMENT_PATTERN = r"(?s)(<listOfReactions\b[^>]*>.*</listOfReactions>)"
REACTIONS_PATTERN = r"(?s)<listOfReactions\b[^>]*>(.*)</listOfReactions>"

for folder in (PROMPT_FOLDER, RESPONSE_FOLDER, SUBMISSION_FOLDER, SCORE_FOLDER):
    Path(folder).mkdir(parents=True, exist_ok=True)
instances = sorted(path.name for path in Path(INPUT_FOLDER).iterdir())
for instance in instances:
    scigym_once.create_prompt(instance, input_folder=INPUT_FOLDER, file_name=FILE_NAME, template=TEMPLATE, placeholder=PLACEHOLDER,
                              prompt_folder=PROMPT_FOLDER)
for instance in instances:
    scigym_once.ask_model(instance, prompt_folder=PROMPT_FOLDER, response_folder=RESPONSE_FOLDER, endpoint_path="/chat/completions",
                          model="Qwen3-0.6B-Q8_0", max_tokens=4096, temperature=0.6, top_k=20, top_p=0.95,
                          min_p=0.0, repeat_penalty=1.0, seed=0, timeout_seconds=1800)
    scigym_once.extract_model(instance, input_folder=INPUT_FOLDER, file_name=FILE_NAME, response_folder=RESPONSE_FOLDER,
                              submission_folder=SUBMISSION_FOLDER, block_pattern=BLOCK_PATTERN, element_pattern=ELEMENT_PATTERN,
                              reactions_pattern=REACTIONS_PATTERN)
    scigym_once.evaluate_model(instance, answer_folder=ANSWER_FOLDER, submission_folder=SUBMISSION_FOLDER, score_folder=SCORE_FOLDER,
                               task_difficulty="fully_observable", invalid_submission_error=1.0)
scigym_once.mean_error(instances, score_folder=SCORE_FOLDER, output_file=OUTPUT_FILE, key="simulationTrajectoryError")
