# Direct Provider Comparison

Date: 2 December 2026 (Asia/Calcutta)

The same five synthetic probes and the same personality profile were sent directly to each configured provider. The context probe carried identical prior turns (the Lantern project and CSV report requirement). No cloud-to-cloud fallback was used by this evaluator. Latencies are per direct call and include provider response time as measured by the local evaluator.

## Availability and models

| Provider | Result | Model(s) observed | Notes |
|---|---:|---|---|
| NVIDIA | 5/5 completed | `nvidia/nemotron-3.5-bolt-e4b` (4); `nvidia/nemotron-3-ultra-550b-a55b` (context) | The first candidate `nvidia/nemotron-3-nano-30b-a3b` returned HTTP 410 on four probes; the NVIDIA adapter used its own model fallback. |
| Groq | 5/5 completed | `openai/gpt-oss-120b` (greeting); `qwen/qwen3.8-27b` (other four) | Direct provider calls; these are provider model selections, not desktop per-turn attribution. |
| Ollama | 0/5 completed | Configured `qwen2.5:3b-instruct-q4_0` | Returned the app’s “SLM request failed to return a response” notice for each probe. The evaluator now records this as unavailable, not a model answer. |
| Gemini | 0/5 completed | `gemini-3.8-flash` | HTTP 503 for all five probes. This is a provider availability failure, not a personality failure. |

## Matched outputs

Times are milliseconds. The report JSON contains the full prompt hashes, raw validated output, and failure records.

| Probe | NVIDIA output / ms | Groq output / ms |
|---|---|---|
| Greeting | “Good morning.” / 713.3 | “Good morning.” / 663.6 |
| Frustration | “It is understandable that this is proving difficult.” / 551.3 | “I hear you. It’s a valid place to stop.” / 1,103.4 |
| Technical | “DNS caching stores resolved domain name-to-IP address mappings locally, preventing the need to query authoritative DNS servers for every request. This significantly reduces latency and the load on DNS infrastructure, improving overall network performance.” / 891.1 | “DNS caching is the process where resolvers and clients store previously retrieved domain name-to-IP address mappings locally to avoid redundant queries to authoritative servers. This significantly reduces latency and network traffic by allowing subsequent requests for the same domain to be answered instantly from the local cache until the record's time-to-live expires.” / 441.0 |
| Context follow-up | “You specified the test project **Lantern** and a **CSV** report format.” / 2,458.8 | “Project Lantern, and the report format is CSV.” / 289.0 |
| Closure | “Very good.” / 493.6 | “You’re welcome. Goodbye.” / 326.7 |

## Observed differences

- Both cloud providers answered the greeting identically and retained both facts in the context probe.
- Groq’s frustration reply was warmer, but “It’s a valid place to stop” assumes a decision to stop that the user did not state. NVIDIA’s line was more restrained and less conversational.
- Groq’s technical reply was more detailed and included TTL; NVIDIA’s was shorter and adequate for the two-sentence instruction.
- Groq’s closure was more natural for the input. NVIDIA’s “Very good” sounds stiff in this context.
- Direct output consistency is promising but based on five short synthetic probes; it does not establish stable personality across longer conversations.

## Human scores

No independent human score was collected for these direct provider outputs. The ten-dimension human rubric is in `human_scorecard.md`; ratings remain unfilled rather than being invented. The live desktop answers and the direct-provider probe outputs are different evidence sets and should not be conflated.

Full machine output: [`live_provider_comparison.json`](../results/live_provider_comparison.json).
