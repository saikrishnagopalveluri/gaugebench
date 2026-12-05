# GaugeBench v1 results

Tasks: 150 (5 families x 3 capture levels, 10 each)

| Model | Answered | Overall | 95% CI | Read value | Zone band | Setpoint delta | Alarm yes/no | Compare two | clean | field | harsh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 150/150 | 76.7% | 69-83% | 70% | 97% | 30% | 100% | 87% | 76% | 76% | 78% |
| gemini-3.5-flash (partial) | 23/150 | 78.3% | 58-90% | 80% | 100% | 20% | 100% | 100% | 80% | 62% | 100% |
| gemma-4-31b-it | 150/150 | 76.0% | 69-82% | 63% | 100% | 20% | 100% | 97% | 74% | 72% | 82% |

Partial runs (gemini-3.5-flash) stopped at the API free-tier daily request cap. Their scores cover only the tasks answered, so compare them with care: the wide CI shows the uncertainty.

Tasks every model got wrong: 4; tasks every model got right: 15 of 23.