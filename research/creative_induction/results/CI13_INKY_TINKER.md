# CI-13 authenticated Inkling smoke

The runner used the configured `TINKER_API_KEY` and Tinker’s OpenAI-compatible API. The hosted model was `thinkingmachines/Inkling-2-Mini:peft:65536:free`. The smoke sent one request with a 4,096 completion-token cap. The provider returned 240 prompt tokens and 1,569 completion tokens in 12.81 seconds. The response parsed and produced one independently verified candidate, for 0.553 verified candidates per thousand provider tokens in this request. The response digest and operator certificate are recorded in the [receipt](CI13_INKY_TINKER_RECEIPT.json). [Tinker inference API](https://tinker-docs.thinkingmachines.ai/inference/openai/overview/)

The model proposed `not(xor(a, b))`, the known Boolean XNOR operator. The independent interpreter replayed its certificate on all four assignments to the two inputs. A separate exploratory authenticated call returned the same operator with 240 prompt and 2,063 completion tokens. Earlier calls with 384, 512, and 1,024 completion-token caps ended at the length limit.

The default-route run executed 1,155 public arm/world/regime episodes and replayed 918 executable receipts. The teacher library had a Boolean macro. The teacher arm used semantic search for worlds where the macro did not apply.

| Resource regime | Teacher library exact /35 | Semantic exact /35 |
| --- | ---: | ---: |
| Expensive observations | 11 | 11 |
| Expensive computation | 26 | 29 |
| Combined | 25 | 25 |

The API smoke establishes authenticated sampling, parsing, and finite verification. The addition reduced exact recovery under the expensive-computation profile. The export counted 99,131 serialized cl100k_base tokens across eight semantic roots. Live capability uplift and private confirmation remain unmeasured.
