# CHANGELOG

## 3.19.0 (2026-12-21)

MLflow 3.19.0 helps you investigate agent failures, find relevant traces, and turn production examples into regression tests.

### Major New Features

- **[Run Issue Detection from Python](https://mlflow.org/docs/latest/genai/eval-monitor/ai-insights/detect-issues/)**: Start an experimental issue detection run from a notebook or job, then inspect its progress and trace evidence. A self-hosted server needs SQL, background jobs, and a configured model. (#27639, #27643, #27644, #28525, @tanghaoji; #28154, #28604, #29218, #29226, #29227, #29230, #29235, #29239, @B-Step62)
- **[Find Traces and Browse Session Hierarchies](https://mlflow.org/docs/latest/genai/tracing/search-traces/)**: Preview AI-generated filters with a configured AI Gateway endpoint, search with trace-name lists or numeric assessment comparisons, and browse configured session groups in the Traces UI. (#28089, #29177, #29197, #29205, #29240, #29175, #29198, #29209, #29202, @B-Step62; #28962, @greglum; #28871, @tanghaoji)
- **[Turn Traces and Playground Prompts into Regression Tests](https://mlflow.org/docs/latest/genai/datasets/)**: Add traces from an experiment to a single-turn evaluation dataset, save examples from the Prompt Playground, and review dataset records in Pretty, JSON, or YAML. (#29228, #29219, @B-Step62; #24347, @joelrobin18)

### Breaking Changes

- Use Python 3.11 or newer to install `mlflow`, `mlflow-skinny`, or `mlflow-tracing`. (#27252, @harupy)
- Back workspace listings with explicit resource read grants. A workspace-level `USE` grant alone no longer gives callers visibility of resources they cannot read. (#27280, @a-gajam)
- Embedded MCP server, registered-model, and prompt version details now respect version-tier `DENY` grants. Use an account with the applicable version permissions when retrieving those details. (#28776, @mlflow-app)
- Manage direct user permissions through the user permission API. The role API rejects updates to reserved per-user roles. (#28780, @mlflow-app)
- Supply explicit credentials for Databricks AI Gateway secrets. When changing a Gateway secret's upstream `api_base` or `auth_url`, send the corresponding `secret_value` with the update. (#28409, #28694, @mlflow-app)
- Provide a valid Google Cloud service-account key for Vertex AI Gateway endpoints. Prefer a service-account JSON value when configuring credentials through a remote MLflow server. (#28184, @mlflow-app)
- Set Portkey provider headers in the AI Gateway endpoint configuration. Caller-supplied `x-portkey-*` headers are no longer forwarded. (#28526, @mlflow-app)
- Use Azure Data Lake Storage hostnames when configuring `abfss://` artifact URIs. (#28598, @mlflow-app)
- With `MLFLOW_ALLOW_MODEL_CODE_EXECUTION=false`, PyFunc Spark UDF creation and building wheels from a model's requirements are rejected. (#28603, #28660, @mlflow-app)
- Check server logs for Python tracebacks from the PyFunc scoring server. Scoring error responses no longer include a `stack_trace` field. (#28261, @mlflow-app)
- Send valid JSON in requests that use protobuf-backed API schemas. Payloads that fail parsing now return an error. (#28510, @mlflow-app)
- Keep OTLP export batches within `MLFLOW_OTLP_MAX_SPANS_PER_REQUEST`, which defaults to 10,000 spans per request. (#28285, @mlflow-app)

**Database upgrade:** Back up the SQL backend, stop MLflow servers and other writers, run `mlflow db upgrade <database-url>` with MLflow 3.19.0, and then restart on the new version. See the [database upgrade guide](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/).

### Other Assorted Features & Improvements:

- [Evaluation / UI] Show how to register a custom code judge (#29266, @B-Step62)
- [Evaluation / UI] Group and search judge templates (#29265, @B-Step62)
- [Evaluation / Tracking] Resolve issues when a linked pull request merges (#29262, @B-Step62)
- [Evaluation / UI] Edit registered judge tag pills (#29250, @B-Step62)
- [Evaluation / Tracking / UI] Generate filters for training and evaluation runs (#29249, @B-Step62)
- [Evaluation / UI] Save pull request links on issues (#29241, @B-Step62)
- [UI] Make issue status actions explicit (#28452, @B-Step62)
- [Evaluation / UI] Polish focused review queue layout (#29092, @B-Step62)
- [UI] Color compare-run plots by run (#28562, @B-Step62)
- [UI] Adopt DBUI v2 tokens in the app shell (#28600, @B-Step62)
- [Evaluation / UI] Show run artifacts in the evaluation run sidebar (#29075, @B-Step62)
- [Evaluation / UI] Show and filter registered judge tags (#29246, @B-Step62)
- [Evaluation / UI] Persist column ordering in evaluation results (#29132, @B-Step62)
- [UI] Improve trace table skeleton performance (#28883, @B-Step62)
- [UI] Add personal review view for custom queues (#28454, @B-Step62)
- [Tracing / UI] Show selected issue detection during active runs (#28453, @B-Step62)
- [Evaluation / Tracking] Preserve scorer tags in the Python REST client (#29236, @B-Step62)
- [UI] Add direct experiment tag management (#28595, @B-Step62)
- [Tracing / UI] Render session turns while traces load (#29023, @B-Step62)
- [Evaluation / UI] Retry failed registered judges from trace feedback (#29234, @B-Step62)
- [Evaluation / UI] Open a pull request from an issue fix (#29233, @B-Step62)
- [UI] Improve single-run model metric chart layout (#28521, @B-Step62)
- [Evaluation / Tracking] Store tags on registered scorers (#29220, @B-Step62)
- [Evaluation / UI] Show recent feedback counts on judge cards (#29224, @B-Step62)
- [Evaluation / UI] Unify the Run judge picker and creation form (#29222, @B-Step62)
- [Evaluation / UI] Estimate weekly runs in judge settings (#29225, @B-Step62)
- [Evaluation / UI] Add bulk actions to the Judges page (#29223, @B-Step62)
- [Tracing / UI] Show selected trace actions in a floating bar (#29216, @B-Step62)
- [Tracing / UI] Show unread issues in the Issues list (#29221, @B-Step62)
- [Evaluation / UI] Show bulk actions below the evaluation dataset table (#29214, @B-Step62)
- [Tracing / UI] Expand or collapse truncated session messages together (#29213, @B-Step62)
- [Evaluation / UI] Edit quality criteria from the evaluation runs table (#29208, @B-Step62)
- [Tracing / UI] Highlight search matches in formatted trace details (#29199, @B-Step62)
- [Evaluation / UI] Show quality criteria on evaluation runs (#29192, @B-Step62)
- [Evaluation / UI] Add bulk actions to evaluation run pickers (#29157, @B-Step62)
- [Tracing / UI] Highlight tool-call arguments and code in the trace drawer (#29176, @B-Step62)
- [Evaluation / Tracing / UI] Search evaluation run traces by scorer rationale (#29155, @B-Step62)
- [Evaluation / UI] Download selected evaluation runs from the Actions menu (#29186, @B-Step62)
- [Tracing / UI] Suggest recent feedback names in assessment forms (#29162, @B-Step62)
- [Tracing / UI] Show older trace activity on the GenAI experiment overview (#29178, @B-Step62)
- [Tracing / UI] Show scorer version and judge link on trace feedback (#29164, @B-Step62)
- [Tracing / UI] Show initials for human assessment sources (#29163, @B-Step62)
- [Gateway] Translate `reasoning_effort` for Gemini and Anthropic in AI Gateway chat (#29133, @mlflow-app)
- [Tracing] Add JSON Lines export and automatic pagination to `mlflow traces search` (#28626, @joelrobin18)
- [Models / Tracking] Honor MLFLOW_ALLOW_MODEL_CODE_EXECUTION during pip requirement inference (#29069, @jonburdo)
- [Evaluation] Support `--inference-params` in `mlflow scorers register-llm-judge` (#28969, @greglum)
- [Models / Tracing] Update supported `openai` versions to 2.13.0 through 3.66.0 (#28976, @harupy)
- [Tracking] Seed Skill and MCP Registry entries in the MLflow demo (#28515, @HumairAK)
- [Evaluation] Add `assign_review_queue_items` to the Databricks review queue client (#28889, @joshuawong-db)
- [Tracing / Tracking] Add `mlflow.set_agent` to set up a GenAI experiment with Unity Catalog trace storage (#28527, @harupy)
- [Evaluation] Add per-item assignees to `mlflow.genai.databricks.review_queues` (#28280, @joshuawong-db)
- [Docs / Gateway / Tracing / Tracking] Introduce pluggable trace stores with `AbstractTraceStore` (#27263, @mprahl)
- [Docs / Tracing / Tracking / UI] Serve the tracking MCP tools over HTTP with `--enable-mcp` (#28243, @mprahl)
- [Tracing] Record async Groq calls in `mlflow.groq.autolog()` traces (#28607, @woooj02)
- [Docs / Tracing] TypeScript SDK: read and write trace data at `s3://` artifact locations (#28373, @mlflow-app)
- [Gateway / Tracing] Add `exclude_content` option to AI Gateway endpoints for content-free tracing (#24420, @joelrobin18)
- [Docs / Evaluation] Support the Gemini Decisions API in `make_judge()` (#28491, @joelrobin18)
- [Tracing] Record streaming chat completions in `mlflow.mistral.autolog()` traces (#28142, @woooj02)
- [Gateway / Prompts / UI] Add "Try in Playground" button to the AI Gateway endpoint page (#27593, @joelrobin18)
- [Tracking] Allow `python`/`python3` in the Assistant sandbox without a project directory (#28374, @mlflow-app)
- [Evaluation] Look up Databricks review questions by title, and upsert them with `create_review_question(overwrite=True)` (#28334, @aaronteo-db)
- [Gateway] Bedrock guardrail support (#26608, @hyebae)
- [Evaluation] Add `sync_review_queue_to_dataset` for Databricks review queues and labeling sessions (#28190, @aaronteo-db)
- [Tracking] Authorize ListScorers by scorer identity before loading payloads (#27739, @jonburdo)
- [Evaluation] Support labeling sessions in `get_review_queue` and `delete_review_queue`, and add `ReviewQueue.url` (#28183, @aaronteo-db)
- [Evaluation] Grant reviewers access when items are added to a Databricks review queue (#28181, @aaronteo-db)
- [Evaluation] Accept labeling sessions in `add_review_queue_items` (#28179, @aaronteo-db)
- [Docs / Evaluation] Log `assessment_logging_error_count` in `mlflow.genai.evaluate` run metrics (#28316, @tharun026)
- [Evaluation] Accept traces and datasets by name in `add_review_queue_items` (#28178, @aaronteo-db)
- [Tracing] Allow the MLflow TypeScript SDK to use an isolated tracer provider (#28158, @AtelyPham)
- [Evaluation] Grant reviewers access when they're added to a Databricks review queue (#28162, @aaronteo-db)
- [Evaluation] Support labeling sessions and batch updates in Databricks review queue member functions (#28161, @aaronteo-db)
- [Docs / Gateway / UI] Add minutes and hours as AI Gateway budget reset periods in the UI (#28106, @joelrobin18)
- [Evaluation] Add `migrate_labeling_session` to `mlflow.genai.databricks.review_queues` (#28110, @aaronteo-db)
- [Tracing] Record streaming chat completions in `mlflow.groq.autolog()` traces (#27287, @woooj02)
- [UI] Add an experiment Settings page (#27982, @linda-luo-db)
- [Docs / Evaluation] Add `guidelines` and `unalign(guideline_indices=...)` to drop specific MemAlign guidelines (#27894, @smoorjani)
- [Tracing] Trace Gemini streaming calls (`generate_content_stream`, `send_message_stream`) in `mlflow.gemini.autolog` (#27790, @eddii1)
- [Docs / Evaluation] Add `retrieval_fields` to `MemAlignOptimizer` to choose which judge fields drive episodic retrieval (#27886, @smoorjani)
- [Evaluation] Fetch MemAlign episodic memory traces in parallel when loading a registered judge (#27928, @smoorjani)
- [Tracing] Add `agent_setup_script` telemetry to `setup.sh` (#27939, @smoorjani)
- [Evaluation] Make `Safety` judge write its rationale before its verdict (#27970, @cravani)
- [Models / Tracing] Support DSPy 3.5 in the `dspy` flavor and autologging (#27910, @mlflow-app)
- [Docs / Gateway / UI] Show AI Gateway usage by MLflow feature on the Usage dashboard (#27634, @joelrobin18)
- [Model Registry] Register Unity Catalog models whose weights are in a volume (#27625, @erarpitagarwal)
- [Docs / Tracking / UI] Add a persistent page-size selector to the Runs UI (#27682, @msk-psp)
- [Evaluation] Log a per-scorer error count in `mlflow.genai.evaluate()` run metrics (#27504, @ashwingadhave)
- [Evaluation / Gateway / Prompts] Attribute AI Gateway calls to the MLflow feature that makes them (#27632, @joelrobin18)
- [Tracking] Support `delete_experiment_tag` on Databricks tracking servers (#27687, @tanghaoji)
- [Gateway] Add SAP AI Core UI to the AI Gateway via LiteLLM (#27395, @YannikKoe)
- [Tracing / Tracking] Add `mlflow.tracing.get_default_trace_location` (#27125, @harupy)
- [Gateway / UI] Support per-endpoint and per-user budget policies in the gateway budgets UI (#24372, @joelrobin18)

Bug fixes:

- [Tracing] Fix lost traces for sequential `ainvoke` calls with `run_tracer_inline=True` in LangChain autolog (#29272, @mlflow-app)
- [UI] Encode logged model IDs in UI request paths and only follow web signed download URLs (#29242, @mlflow-app)
- [Tracing / UI] Bound rendering for large trace chat, reasoning, and tool text (#29264, @B-Step62)
- [Tracing / UI] Reveal offscreen matches in large trace text (#29245, @B-Step62)
- [Tracing / UI] Preserve trace view state across span refreshes (#29251, @B-Step62)
- [UI] Quote trace metadata keys and validate unsupported filters (#28101, @B-Step62)
- [Tracing / UI] Reuse parsed trace payloads and bound JSON rendering (#27857, @B-Step62)
- [Evaluation / UI] Respect disabled AI Gateway in scorer previews (#29244, @B-Step62)
- [Tracing / UI] Batch and cancel Find in trace searches (#29232, @B-Step62)
- [UI] Explain how to request access when issue detection is denied (#28080, @B-Step62)
- [Tracing / UI] Skip redundant search for canonical session links (#28528, @B-Step62)
- [UI] Replace MLflow Font Awesome icons (#28516, @B-Step62)
- [Tracing / UI] Avoid rerendering the traces page while typing a search (#28589, @B-Step62)
- [UI] Use container radii for run detail tables (#28733, @B-Step62)
- [UI] Dispatch trace searches before rendering loading rows (#28575, @B-Step62)
- [UI] Fix log scaling for metric X axes (#28605, @B-Step62)
- [Evaluation / UI] Respect disabled AI Gateway in judge run dialogs (#29238, @B-Step62)
- [UI] Use subtle tint for selected logged models (#28735, @B-Step62)
- [Tracing / UI] Bound expanded trace documents and non-JSON snippets (#29237, @B-Step62)
- [UI] Use semantic sizing for unified search (#28738, @B-Step62)
- [Evaluation / UI] Open the recorded judge version from evaluation runs (#29215, @B-Step62)
- [Evaluation / UI] Prefer stored datasets across evaluation runs (#29231, @B-Step62)
- [Tracing / UI] Parse large trace JSON responses in a browser worker (#27864, @B-Step62)
- [Tracing / UI] Isolate trace controls from tree content updates (#27852, @B-Step62)
- [Tracing / UI] Skip repeated trace IDs in drawer navigation (#28950, @B-Step62)
- [Tracing / UI] Avoid materializing span payloads when checking content tabs (#27879, @B-Step62)
- [Model Registry / Tracking / UI] Parse page parameters regardless of query order (#28963, @B-Step62)
- [Tracing] Fail issue detection when annotations are denied (#28467, @B-Step62)
- [Tracing / UI] Keep the active Find in trace match across refreshes (#29229, @B-Step62)
- [UI] Use semantic run status fills and inherited icon color (#28732, @B-Step62)
- [UI] Use theme text colors in evaluation dataset JSON previews (#28564, @B-Step62)
- [Evaluation / Tracking] Fix evaluation dataset upserts after scalar outputs (#28866, @joelrobin18)
- [Evaluation / Tracking] Fix evaluation dataset tag deletion for special characters (#28868, @joelrobin18)
- [Evaluation] Check every verdict of multi-feedback RAG judges in `EvaluationResult.passed` (#29212, @mlflow-app)
- [Evaluation / UI] Fix review queue empty-state actions and guidance (#29160, @B-Step62)
- [Model Registry / Tracking] Tie logged models to their experiment's lifecycle in `delete_experiment`, `restore_experiment`, and `mlflow gc` (#29120, @mlflow-app)
- [Evaluation] Fix failure counts for scorers that return multiple feedback items (#28682, @joelrobin18)
- [Tracing] Preserve `rationale`, `overrides` and `valid` on `Expectation` assessments (#29117, @mlflow-app)
- [Evaluation] Preserve `include_timing_in_conversation` when serializing `InstructionsJudge` (#29112, @mlflow-app)
- [Tracing] Exclude `mlflow.*` system tags when merging child trace tags in `mlflow.add_trace` (#29010, @mlflow-app)
- [Tracking] Read FileStore files as UTF-8 in `mlflow migrate-filestore` (#29099, @mlflow-app)
- [Tracking] Return 404 instead of 503 for artifact proxy endpoints under --no-serve-artifacts (#29096, @mlflow-app)
- [Deployments] Fetch all SageMaker endpoints in `list_deployments` (#15866, @dennis-johnson-dev)
- [Models / Tracking] Create the Keras model directory before saving `input_example` (#16315, @adi250491)
- [UI] Fix `ImageReducer` dropping valid images after a malformed filename (#26847, @anikeaty08)
- [Gateway] Preserve fractional AI Gateway traffic weights (#28681, @joelrobin18)
- [Tracing] Split Unity Catalog span exports into requests under the ingest size limit (#29085, @aaronteo-db)
- [Tracing / Tracking] Scope proxied trace artifact reads to the request workspace in `_get_servable_proxied_artifact_repo` (#29083, @mlflow-app)
- [Docs] Bind `docker-compose` published ports to `127.0.0.1` (#29076, @harupy)
- [Evaluation] Preserve evaluation dataset expectations in conversation simulator (#29068, @B-Step62)
- [UI] Fix the scorer preview's Cancel button and line up its trace controls with its assessment cards (#29018, @linda-luo-db)
- [Tracing] Cap inline media per span for Unity Catalog traces (#29022, @aaronteo-db)
- [Tracing / UI] Align overview/gateway chart queries to the oldest time bucket so it isn't partially dropped (#28984, @mlflow-app)
- [Tracking] Make file store `LIKE`/`ILIKE` match newlines like SQL `LIKE` (#29017, @mlflow-app)
- [Models] Resolve Windows-style `model_code_path` when loading models from code on POSIX (#29016, @mlflow-app)
- [UI] Color uppercase `PASS`/`FAIL` assessment values in `AssessmentDisplayValue` (#29014, @mlflow-app)
- [UI] Switch generated runs charts back to bar charts when no run has multiple steps (#29013, @mlflow-app)
- [Tracking] Remove global `logging.basicConfig` call from `mlflow.pytorch` Lightning autologging (#29012, @mlflow-app)
- [Model Registry] Normalize empty `model_id` to `None` for Unity Catalog model versions to fix `copy_model_version` (#29004, @mlflow-app)
- [Tracing] Trace parsed output for `with_streaming_response` calls in OpenAI autolog (fixes OpenAI Agents streaming) (#29003, @mlflow-app)
- [Tracking] Skip directory marker objects in `GCSArtifactRepository.list_artifacts` (#29000, @mlflow-app)
- [Evaluation] Preserve managed dataset identity for `ConversationSimulator` evaluations (#28989, @mlflow-app)
- [Gateway] Reject `top_k` with 422 for Bedrock Titan and AI21 completions (#28979, @mlflow-app)
- [Tracing] Export cache token counts as `gen_ai.usage.cache_read/cache_write.input_tokens` in GenAI semconv translator (#28982, @mlflow-app)
- [Evaluation] Enforce `max_issues` on the final issue discovery result (#28975, @mlflow-app)
- [Evaluation] Stop treating numbers containing `429` as rate-limit errors in `is_rate_limit_error` (#28973, @mlflow-app)
- [Gateway] Reject `.` and `..` path segments in the AI Gateway raw proxy (#28447, @mlflow-app)
- [Gateway] Keep existing gateway endpoint grants when the Assistant grants USE on its managed endpoints (#28781, @mlflow-app)
- [Gateway] Resolve AI Gateway raw proxy paths under `/serving-endpoints` for Databricks endpoints (#28841, @mlflow-app)
- [Tracking] Fix `search_logged_models` pagination with empty `filter_string` or `order_by` in SQL store (#28960, @mlflow-app)
- [Tracing] Prevent `log_spans` from overwriting a custom trace preview written concurrently by `start_trace` (#28958, @mlflow-app)
- [Tracking] Refuse backslash-separated artifact proxy paths in the auth app (#28849, @mlflow-app)
- [Evaluation] Pass `inference_params` to the judge model in the remaining built-in scorers (#28714, @Anirudh-Mishra)
- [UI] Quote transport, registry flag and package spec in MCP registry install commands (#28842, @mlflow-app)
- [Gateway] Read AI Gateway endpoint config from the database on every call so updates reach all server workers (#28900, @mlflow-app)
- [Model Registry / Tracking] Bind `CreateModelVersion` `run_id` to the logged model source run and require run update for `source_run_id` (#28902, @mlflow-app)
- [Tracking] Validate chunk length against the requested range in `download_chunk` (#28936, @mlflow-app)
- [Tracing] Keep integer feedback values exact through a tracking server (#28892, @tanghaoji)
- [Tracking] Require a canonical path for the notebook trace renderer `X-Frame-Options` exemption (#28928, @tanghaoji)
- [Tracing / UI] Type trace attachment `blob:` URLs as downloads unless rendered inline (#28921, @tanghaoji)
- [Gateway] Remove all model linkages when detaching from an AI Gateway endpoint (#28683, @joelrobin18)
- [UI] Center loaded video previews in `ShowArtifactVideoView` (#27774, @ViktorBystrov72)
- [UI] Fix unreadable neutral badge text in custom view `AssessmentCard` (#28911, @mlflow-app)
- [Evaluation] Sum token usage across tool-calling iterations in the LiteLLM judge adapter (#28910, @mlflow-app)
- [Evaluation] Accept an API base as `make_judge(base_url=...)` for chat providers (#28875, @tanghaoji)
- [Model Registry] Keep unreadable rows out of basic-auth registry search page tokens (#28840, @tanghaoji)
- [Tracing] Group `4` and `4.0` together in the `assessment_value` trace metrics dimension (#28895, @tanghaoji)
- [Tracing] Fix `mlflow traces` CLI to use `info.execution_duration_ms` for trace duration (#28897, @mlflow-app)
- [Evaluation / UI] Remove "Let's think step by step" rationale instruction from built-in judge prompts (#28894, @mlflow-app)
- [Gateway] Preserve upstream error status in gateway `send_request` when a JSON error body does not parse (#28891, @mlflow-app)
- [Evaluation / Models] Load `mlflow.types.llm` model signatures lazily so judges can be called on `mlflow-skinny` without numpy (#28886, @tanghaoji)
- [Tracking / UI] Treat `.jsonl` and `.env` files as `text/plain` in mime type detection (#26338, @harshal-paltse)
- [Evaluation / Gateway] Defer pandas and numpy imports so `make_judge()` works on `mlflow-skinny` without pandas (#28872, @mlflow-app)
- [Evaluation] Fix `None` for list and dict expectations in the evaluation result DataFrame (#28864, @tanghaoji)
- [Gateway] Preserve upstream error status in gateway `send_request` for unsupported content types (#28857, @mlflow-app)
- [Evaluation] Skip available-tools LLM lookup in `ToolCallCorrectness` exact match (#28853, @mlflow-app)
- [Tracking] Fix `conv_longdate_to_str` `OSError` on Windows for near-epoch timestamps (#28848, @mlflow-app)
- [Gateway / UI] Show errors when Gateway endpoint or usage requests fail (#28619, @joelrobin18)
- [Gateway / UI] Fix AI Gateway endpoint save error handling (#28621, @joelrobin18)
- [Gateway / UI] Keep AI Gateway traffic-split row state with its model (#28622, @joelrobin18)
- [Gateway] Preserve upstream HTTP status for string and null Gateway errors (#28685, @joelrobin18)
- [Tracing] Compare numbers by value in assessment `=` and `!=` trace filters (#28839, @tanghaoji)
- [Gateway] Resolve sanitizing guardrail action endpoints in the guarded request's workspace (#28794, @mlflow-app)
- [Evaluation / Tracking] Filter basic-auth evaluation dataset search results by the dataset read rule (#28796, @mlflow-app)
- [Prompts / Tracking] Require create and refresh permissions for demo generate and limit demo cleanup to demo data (#28751, @mlflow-app)
- [Model Registry] Reject registered model names ending in a space or period in the registry `FileStore` on Windows (#28819, @tanghaoji)
- [Tracing] Match reserved trace tag keys exactly when selecting archived payloads for deletion (#28798, @mlflow-app)
- [Tracking] Use timestamp-specific timezone labels in `conv_longdate_to_str` (#26550, @BlueRaddish)
- [Tracking] Stop `TraceInfoV2.from_dict` from mutating the caller's dictionary (#27253, @ShussMiao)
- [Model Registry / Tracking] Reject FileStore keys with a segment ending in a space or period on Windows (#28812, @tanghaoji)
- [Evaluation] Use the scorer's model when `ToolCallEfficiency` and `ToolCallCorrectness` extract tools from a trace (#28662, @Anirudh-Mishra)
- [Tracking] Paginate `mlflow runs list` so it returns every run (#28328, @chriselli-dev)
- [Tracking] Hide other users' `__user_<id>__` roles from role read APIs for non-managers (#28755, @mlflow-app)
- [Tracking] Handle case-insensitive text extensions in `_guess_mime_type` (#26535, @BlueRaddish)
- [Gateway] Reject LiteLLM `oauth_*` client-credentials options in gateway requests and secrets (#28814, @tanghaoji)
- [Gateway / UI] Allow credential-free authentication in the Gateway endpoint editor (#28684, @joelrobin18)
- [Tracing / UI] Show all distinct errors in grouped assessment previews (#28488, @joelrobin18)
- [Evaluation / Tracing / UI] Show a confirmation after adding traces to evaluation datasets (#28584, @joelrobin18)
- [Tracing] Fix `run_tracer_inline` nesting async LangGraph spans under already-ended spans (#28790, @mlflow-app)
- [Evaluation] Binarize RAGAS scores only on a user-provided `threshold` in `RagasScorer` (#28791, @mlflow-app)
- [Evaluation] Treat floating-point noise between paired scores as ties in `compare_evaluations` (#28786, @mlflow-app)
- [Gateway / Tracing] Fix gateway `exclude_content` leaking error messages in span status with OpenTelemetry 1.46 (#28772, @mlflow-app)
- [Models] Check `MLFLOW_ALLOW_MODEL_CODE_EXECUTION` in `mlflow.h2o.load_model` (#28710, @mlflow-app)
- [Models / Scoring] Fix schema enforcement for optional integer columns in lists of dictionaries (#28754, @aaronteo-db)
- [Evaluation / Tracing / UI] Show zero token counts in the traces table Tokens cell instead of a dash (#28750, @mlflow-app)
- [Evaluation] Show Unix epoch timestamps in `mlflow datasets list` table output (#28744, @mlflow-app)
- [Evaluation] Keep scorer feedback when an expectation shares its name in `result_df` (#28737, @mlflow-app)
- [Gateway / UI] Fix keyboard access to the AI Gateway model selector (#28620, @joelrobin18)
- [Tracking] Avoid overwriting existing columns when `load_table` resolves `extra_columns` name conflicts (#28703, @mlflow-app)
- [Tracking] Create missing `dst_path` in `HTTPDatasetSource.load` (#28701, @mlflow-app)
- [Tracking] Preserve zero `start_time` and `end_time` in `create_run` and `set_terminated` (#28699, @mlflow-app)
- [Scoring] Copy param defaults in `_enforce_params_schema` so in-place changes in `predict` don't leak across requests (#28690, @mlflow-app)
- [Docs / Evaluation] Warn at `register()` when a `@scorer` uses names defined outside its function (#28529, @linda-luo-db)
- [Tracking] Authorize proxied artifact listings against a `path` sent in the request body (#28658, @mlflow-app)
- [UI] Only accept in-app paths for the Settings sidebar `returnTo` back link (#28657, @mlflow-app)
- [Tracing / UI] Include content type in the `useTraceAttachment` query key so each attachment type gets its own Blob URL (#28656, @mlflow-app)
- [Tracing] Read spans from the tracking store in the TypeScript SDK's `getTrace` and `searchTraces` (#28424, @tanghaoji)
- [Evaluation / Tracking] Honor an assessment DENY in the GenAI evaluate endpoint auth check (#28597, @mlflow-app)
- [Tracing] Fix OpenAI calls failing with `partially initialized module 'httpx'` when tracing with litellm installed (#28651, @tanghaoji)
- [Evaluation / Gateway / Tracing] Run scheduled issue detection on an AI Gateway endpoint as the user who chose it (#28645, @tanghaoji)
- [Tracing] Drop Responses API `function_call` blocks when converting LangChain `AIMessage` with tool calls (#28646, @mlflow-app)
- [Model Registry / Tracking] Avoid nested session checkouts in `create_registered_model` and `get_mcp_server_version_by_alias` (#28640, @mlflow-app)
- [Evaluation] Fix unformatted index placeholder in `custom_artifacts` warning (#28624, @mlflow-app)
- [Gateway] Fix assistant text loss in Anthropic tool-call history (#28522, @joelrobin18)
- [Tracking] Raise a tracking-specific error for unsupported tracking store URIs (#28592, @mlflow-app)
- [Evaluation / Gateway / Tracking] Avoid nested SQLAlchemy sessions when resolving gateway endpoints in scorer store methods (#28588, @mlflow-app)
- [Tracking] Stream artifact uploads under `--static-prefix` via the native FastAPI artifact router (#28571, @mlflow-app)
- [Evaluation] Raise a clear error for built-in judges with `model_api="decisions"` on `openai:/` and `gemini:/` models (#28574, @mlflow-app)
- [Build / Tracking] Fix Helm GC job connectivity and allow Kubernetes service FQDNs in default allowed hosts (#28569, @B-Step62)
- [Tracing / UI] Encode session IDs in chat-session route URLs (#28553, @B-Step62)
- [Evaluation] Reject duplicate scorer names in `mlflow.genai.evaluate()` (#28550, @hsuxu929)
- [Tracking] Resolve `.` segments before workspace scoping in artifact proxy and refuse deleting the artifact root (#28457, @mlflow-app)
- [Tracing] Always recompute trace cost and token usage in `log_spans()` for finalized traces (#28554, @mlflow-app)
- [UI] Show the sum of all turns' tokens in the session drawer header (#28532, @mlflow-app)
- [Tracing] Keep base64 media inline for Unity Catalog traces instead of losing it (#28486, @aaronteo-db)
- [Scoring] Quote `pip_requirements_override` entries when installing into `virtualenv`/`uv` environments (#28503, @mlflow-app)
- [Tracking] Make `mlflow artifacts list` include logged model artifacts for `--run-id` (#28504, @mlflow-app)
- [Tracking] Set the active experiment in `set_experiment` when another process creates it first (#28456, @mlflow-app)
- [Tracking] Accept lowercase `like`/`ilike`/`in` comparators in MCP server registry search (#28470, @mlflow-app)
- [Scoring] Split `--pip-requirements-override` in `mlflow models predict` into a list of requirements (#28505, @mlflow-app)
- [Tracking] Avoid nested SQLAlchemy sessions in `set_tag`, `_set_tags`, and `log_inputs` (#28498, @mlflow-app)
- [Tracing / Tracking] Stringify non-string trace tag and metadata values in `SqlAlchemyStore.start_trace` (#28473, @mlflow-app)
- [Tracing] Fix `--extract-fields` wildcard dropping dotted keys in `filter_json_by_fields` (#28464, @mlflow-app)
- [Evaluation] Accept lowercase comparators in evaluation dataset search filters (#28468, @mlflow-app)
- [Evaluation] Apply scorer `pass_if` to explicitly named `Feedback` in `EvaluationResult.passed` (#28490, @mlflow-app)
- [Gateway] Accept SSE `data:` lines without a space in AI Gateway streaming (`strip_sse_prefix`) (#28480, @farisbasha)
- [Tracing / UI] Keep span links current on the experiment Traces page (#28021, @B-Step62)
- [Tracing / UI] Fix trace source filters for displayed names (#28062, @B-Step62)
- [Tracing / UI] Keep small trace drawer entries cached (#28076, @B-Step62)
- [UI] Reuse Runs-table column definitions across refreshes (#28302, @B-Step62)
- [Tracing] End Bedrock stream spans when `converse_stream` or `invoke_model_with_response_stream` raises (#28371, @sepehrasgarian)
- [UI] Give the issue fix Copy button a solid surface (#28134, @B-Step62)
- [Model Registry / UI] Fix empty tag table text contrast (#28073, @B-Step62)
- [UI] Improve Issues selection contrast and theme styling (#28061, @B-Step62)
- [Tracing / UI] Bound collapsed retriever document preview text (#27875, @B-Step62)
- [UI] Preserve experiment tab state while `ExperimentPageTabs` loads metadata (#27849, @B-Step62)
- [Gateway / UI] Avoid unnecessary gateway form renders and repeated model sorting (#27840, @B-Step62)
- [Tracking] Run Assistant tool calls in the chat message's workspace (#28423, @mlflow-app)
- [Tracking] Chain the run repository's error when `runs:/` artifact downloads fail (#28436, @aaronteo-db)
- [Tracking] Include underlying chunk errors when `HttpArtifactRepository` multipart download retries are exhausted (#28382, @mlflow-app)
- [Gateway] Return 409 `RESOURCE_CONFLICT` when deleting a gateway model definition in use by endpoints (#28405, @mlflow-app)
- [Evaluation] Fix Ragas `NonLLMContextRecall` and `NonLLMContextPrecisionWithReference` using retrieved contexts as their own reference (#28260, @shaikn6)
- [Tracing] Accept catalog and schema owners in `get_default_trace_location` (#28389, @harupy)
- [Prompts] Escape literal braces in `PromptVersion.to_single_brace_format` (#28115, @Mani7527)
- [Tracking] Remove id-only link and rollup rows on CASCADE workspace deletion (#28284, @mlflow-app)
- [Tracing / Tracking] Fix `migrate-filestore` dropping list/dict expectation values and assessment timestamps (#28346, @mlflow-app)
- [Evaluation] Read "no"/"false" scorer verdicts as failures in issue detection triage (#28351, @mlflow-app)
- [Tracing] fix(openclaw): keep the parent trace open until its subagents end (#28295, @AtelyPham)
- [Tracing] Skip `traces.json` upload in the TypeScript SDK when the artifact location is not writable (e.g. `s3://`) (#28362, @mlflow-app)
- [Gateway] Reject budget durations whose window would end after the year 9999 and skip such stored policies (#28218, @joelrobin18)
- [Gateway / Tracing] Support `regional_endpoint_uplift_multiplier` in cost tracking (#28337, @TomeHirata)
- [Tracing / Tracking] Fix empty `spans.type` for OTLP-ingested spans (#28344, @HumairAK)
- [Gateway / UI] Report the current budget window instead of an ended one, and refetch the list when a window ends (#28245, @joelrobin18)
- [Gateway] Fix AI Gateway Bedrock embeddings for Cohere Embed models (#28309, @mlflow-app)
- [Tracing] Handle `serialized=None` in LangChain tracer span naming for async LangGraph runs (#28294, @mlflow-app)
- [Tracing / UI] Show loading feedback for trace searches (#28204, @B-Step62)
- [Evaluation / Tracing] Fix async assessment retry for Databricks `NOT_FOUND` errors (#28297, @B-Step62)
- [Evaluation / Tracing] Report the store error when `mlflow.genai.evaluate` cannot read back a tagged trace (#28248, @mlflow-app)
- [Tracking] Fall back to the working directory for git run tags when the main file is git-ignored (#28274, @mlflow-app)
- [Scoring] Apply the model input schema when parsing CSV in `mlflow models predict` (#28234, @mlflow-app)
- [Prompts] Reject `PromptVersion.format` option names in prompt optimization job inputs (#28270, @mlflow-app)
- [Tracing] Trace each `ClaudeSDKClient` turn separately in Claude Agent SDK autolog (#28208, @mlflow-app)
- [Tracing] Trace `ClaudeSDKClient` built with a custom `transport` in Claude Agent SDK autolog (#28271, @tanghaoji)
- [Models] Remove `__pycache__` from logged model after serving input validation (#28269, @mlflow-app)
- [Tracing] fix(openclaw): stop exporting provider sdk spans as separate traces (#28210, @AtelyPham)
- [Model Registry] Key the webhook cache by workspace and event in `delivery.py` (#28238, @mlflow-app)
- [Evaluation] Normalize yes/no and bool values in `majority_vote` ensemble (#28212, @mlflow-app)
- [Evaluation / Tracking] Update evaluation dataset digest when records are deleted (#28250, @mlflow-app)
- [Tracing] fix(openclaw): restore compatibility for @mlflow/mlflow-openclaw (#28164, @AtelyPham)
- [Scoring] Proxy `/health` and `/version` through nginx in model containers (#28230, @mlflow-app)
- [Scoring] Reject `--env-manager uv` in `build-docker` / `generate-dockerfile` before building (#28232, @mlflow-app)
- [Scoring] Bind the model container scoring server to `0.0.0.0:8080` when `DISABLE_NGINX=true` (#28231, @mlflow-app)
- [Evaluation] Fix `compare_evaluations` mixing feedback of runs that evaluated the same traces (#28236, @mlflow-app)
- [Tracing] Fall back to `additional_kwargs` token counts in LlamaIndex autolog when raw usage isn't OpenAI-style (#28198, @mlflow-app)
- [Evaluation / Tracking] Limit `UpsertDatasetRecords` request size and chunk upserts in `RestStore` (#28185, @mlflow-app)
- [Gateway] Fix `_create_provider` for AI Gateway fallback models served through LiteLLM (#28209, @tanghaoji)
- [Gateway / Tracing] Price Vertex AI partner models whose catalog key has a publisher prefix (#28189, @mlflow-app)
- [Gateway] Fix Bedrock Converse tools without `description` or `parameters` (#28168, @mlflow-app)
- [Tracking] Skip the remote telemetry config fetch when forwarding to Databricks (#28175, @tanghaoji)
- [Tracing] Read only the current run's verdicts in issue detection triage (#28111, @tanghaoji)
- [Tracking] Accept offset 0 page tokens in `parse_start_offset_from_page_token` (#28149, @mlflow-app)
- [Evaluation / Tracing] Keep falsy tool outputs when extracting tool calls from traces (#28133, @Mani7527)
- [Tracking] Fix `FileExistsError` race in `make_containing_dirs` during concurrent `FileStore` writes (#28136, @mlflow-app)
- [Tracing] Capture Amazon Nova token usage from `metadata.usage` in Bedrock `invoke_model_with_response_stream` traces (#28139, @mlflow-app)
- [Gateway] Preserve `anyOf` in AI Gateway tool parameter schemas (#28129, @mlflow-app)
- [Model Registry / UI] Fix saved aliases not appearing in the model versions table until reload (unbound `loadModelVersions`) (#28122, @mlflow-app)
- [Model Registry / Prompts] Raise from `get_prompt` when the registry cannot be read instead of returning `None` (#26810, @ericdelorefice)
- [Tracing] Judge traces without a session in issue detection runs that have sessions (#28107, @tanghaoji)
- [Gateway] Do not forward the default `n=1` in OpenAI gateway chat requests (#28058, @Jannik-Hoffmann)
- [Docs / Evaluation] Harden `Guidelines` against instructions embedded in responses (#27996, @harupy)
- [Tracing / Tracking] Reject `=`, `!=`, `IN`, `NOT IN` for `span.attributes.<key>` trace search filters (#28092, @mlflow-app)
- [Tracking] Cap `max_results` at 50,000 in `SearchLoggedModels` and `GetDatasetRecords` (#28100, @mlflow-app)
- [Tracking] Use literal artifact paths when downloading run artifacts with `%XX` or `?` in their names (#28087, @mlflow-app)
- [Tracking] Raise `RESOURCE_ALREADY_EXISTS` when `SqlAlchemyStore.rename_experiment` targets a taken name (#28090, @mlflow-app)
- [Tracing] Show the refusal text in trace response previews (#28074, @chrikrah)
- [Evaluation] Skip scorers on rows where `predict_fn` raised and log `predict_error_count` in `mlflow.genai.evaluate` (#28083, @mlflow-app)
- [Tracking] Skip GPUs whose NVML handle lookup fails in `GPUMonitor` instead of disabling all GPU metrics (#28082, @mlflow-app)
- [Models] Fix `ParamSpec.to_dict` crash on datetime array defaults containing `None` (#28078, @mlflow-app)
- [Gateway] Record the feature and user of AI Gateway requests that a budget rejects (#27946, @joelrobin18)
- [Models] Warn on duplicate or empty input names in `Schema` (#28045, @mlflow-app)
- [Tracing / UI] Preserve the Traces time range when switching saved views (#28040, @B-Step62)
- [Models] Run LlamaIndex Workflow `predict` calls on a persistent event loop (#28041, @mlflow-app)
- [Tracing / UI] Virtualize large trace timelines (#28031, @B-Step62)
- [Tracing / UI] Bound cached trace drawer payloads (#28034, @B-Step62)
- [Tracing / UI] Bound YAML scalar previews before formatting (#28037, @B-Step62)
- [Evaluation] Check only this run's scorer feedback in `EvaluationResult.passed` (#27998, @aaronteo-db)
- [Tracing] Fix deferred trace export race in `MlflowV3SpanExporter` (#26692, @Nikhi00718)
- [Evaluation] Preserve Gemini tool-call `thought_signature` in `GatewayAdapter` judge tool loop (#27652, @mlflow-app)
- [Evaluation] Fix `mlflow.models.evaluate` logging built-in metrics twice when the model has a model ID (#28019, @mlflow-app)
- [Tracking] Pass `y_proba` instead of the deprecated `y_pred` to `log_loss` in sklearn autologging (#28017, @mlflow-app)
- [Tracking] Fix `mlflow runs describe` failing on runs with logged model inputs (#28016, @mlflow-app)
- [Gateway] Drop Gemini `thought_signature` before forwarding chat requests to non-Gemini AI Gateway providers (#28020, @aaronteo-db)
- [Evaluation] Make EvaluationResult.passed fail closed when nothing was checked (#27712, @ravismash)
- [Tracing] Stop building a `WorkspaceClient` and fetching a token per upload in `DatabricksTracingRestStore.log_spans` (#27986, @mlflow-app)
- [Evaluation] Fix MemAlign corpus embedding the `dspy.Example.inputs` method repr instead of the inputs value (#27884, @smoorjani)
- [Gateway] Forward `cache_control` prompt caching markers on the AI Gateway chat route (#27949, @Haarris)
- [Tracing] Match decoded string values for `LIKE`/`ILIKE`/`RLIKE` on assessment filters in `search_traces` (#27915, @mlflow-app)
- [Models] Serialize missing values in float/datetime columns as `null` in input examples (#27989, @mlflow-app)
- [Tracing] Flush pending async trace writes and retry in `log_assessment` when the trace isn't exported yet (#27966, @mlflow-app)
- [Model Registry / Prompts] Reject changes to reserved prompt version tags (template, type, response format, prompt marker) (#27917, @mlflow-app)
- [Scoring] Archive `archive_directory` entries with `tarfile` to treat names literally (#27948, @mlflow-app)
- [Tracing / Tracking] Add `MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS` to bound `search_traces` on PostgreSQL and MySQL (#27943, @mlflow-app)
- [Tracing / UI] Defer parsing unused trace span payloads (#27872, @B-Step62)
- [UI] Defer full YAML collection formatting in collapsed trace previews (#27895, @B-Step62)
- [Tracing / UI] Avoid redundant parsing in trace snippet headers (#27871, @B-Step62)
- [Tracing / UI] Bound trace hierarchy connector elements (#27870, @B-Step62)
- [Tracing / UI] Batch trace timeline label measurements (#27867, @B-Step62)
- [Tracing / UI] Avoid repeated copying when decoding OTLP attribute lists (#27861, @B-Step62)
- [Tracing / UI] Avoid argument limits when calculating trace tree bounds (#27859, @B-Step62)
- [Tracing / UI] Avoid splitting complete trace payloads to render previews (#27858, @B-Step62)
- [Tracing / UI] Avoid crashing trace search on large match sets (#27855, @B-Step62)
- [Tracing / UI] Defer optional trace drawer actions until after paint (#27848, @B-Step62)
- [UI] Gate `Create dataset` on experiment permissions (#27846, @B-Step62)
- [Tracing / UI] Defer workflow layout until the trace graph is shown (#27845, @B-Step62)
- [Models] Skip type-hint signature enforcement in `PyFuncModel.predict_stream` (#27936, @mlflow-app)
- [Tracing] Fix nested database checkout during span ingestion (#26848, @anikeaty08)
- [Tracing / UI] Render DSPy 3.5 LM spans (lm15 `Request`/`Response`) in the trace chat view (#27909, @aaronteo-db)
- [Model Registry / Tracking] Raise `Invalid comparator` for `IN` / `NOT IN` on params, tags and metrics in search filters (#27819, @mlflow-app)
- [Scoring] Fix the unformatted input types in the `spark_udf` no-column-names error (#27902, @farisbasha)
- [Evaluation] Recover verdict from Databricks judge output with unescaped quotes in rationale (#27821, @mlflow-app)
- [Model Registry] Return the renamed model from `MlflowClient.rename_registered_model` (#27799, @VenishPaneliya)
- [Tracing] Record 1-hour prompt-cache writes in `mlflow.bedrock.autolog()` token usage (#27898, @mlflow-app)
- [Tracking] Fix `mlflow.keras.autolog` handling of positional `Model.fit` arguments (#27885, @mlflow-app)
- [Tracing / UI] Resolve trace span links after content updates (#27891, @B-Step62)
- [Tracing / UI] Reuse trace timeline token metrics (#27874, @B-Step62)
- [Tracing / UI] Reuse selected trace payload serialization across tab changes (#27850, @B-Step62)
- [Gateway] Record `ephemeral_1h_input_tokens` in AI Gateway Anthropic passthrough token usage (#27816, @mlflow-app)
- [Tracking] Strip `\\?\` prefix in `validate_path_within_directory` to fix Windows race (#27868, @mlflow-app)
- [Gateway / UI] Fix creating and using Vertex AI Application Default Credentials keys in AI Gateway (#27811, @mlflow-app)
- [Tracing] Decode apostrophes in `Span name` and `Span type` filters (#27837, @B-Step62)
- [UI] Keep `MetricsPlotPanel` loading visible across overlapping history requests (#27836, @B-Step62)
- [Evaluation / Tracing / UI] Keep evaluation trace columns anchored while loading (#27838, @B-Step62)
- [Tracing / UI] Reduce repeated parsing and metric formatting in trace explorer (#27839, @B-Step62)
- [Tracing / UI] Match literal wildcard characters in trace span filters (#27832, @B-Step62)
- [Evaluation / Tracing / UI] Fix custom trace columns in evaluation runs (#27834, @B-Step62)
- [Tracing / UI] Fix span deep links in `TracesV4TraceDrawer` (#27833, @B-Step62)
- [UI] Stop `MetricsPlotPanel` loading spinner after failed history requests (#27831, @B-Step62)
- [Tracing / UI] Fix `UnifiedSearch` ArrowUp with a single suggestion (#27829, @B-Step62)
- [Tracing] Record tool definitions passed as Mistral SDK models in `mlflow.mistral.autolog()` traces (#26959, @woooj02)
- [Gateway / UI] Reject non-ASCII characters in masked API key inputs to catch IME-composed keys (#27719, @mlflow-app)
- [Tracing] Send JSON-looking string span attributes as serialized strings in `Span.to_otel_proto` (#27085, @r14dd)
- [Evaluation] Pass `labels` to multiclass `roc_auc_score` so evaluation doesn't crash when a class is absent (#27783, @mlflow-app)
- [Gateway / Tracing] Mark gateway trace as error when a streamed Responses call ends with `response.failed` (#27776, @aaronteo-db)
- [Models] Accept `StringDtype` date columns in datetime schema enforcement (#26127, @David-Wu1119)
- [Gateway / Tracing] Record gateway trace output for `response.incomplete` and `response.failed` Responses stream events (#27762, @mlflow-app)
- [Scoring] Fix CSV scoring input for models with `datetime` columns in the signature (#27755, @mlflow-app)
- [Tracing] Keep overridden assessment invalid while another override remains in `delete_assessment` (#27743, @mlflow-app)
- [Tracing] Keep all parallel tool calls in Bedrock `converse_stream` autolog spans (#27747, @mlflow-app)
- [Tracking] Include boolean, datetime, and categorical columns in `compute_pandas_digest` (#27726, @mlflow-app)
- [Evaluation] Report scorer errors in `compare_evaluations` and fail `assert_improved()` on them (#27718, @mlflow-app)
- [Evaluation] Skip session scoring when the completion window has not advanced past the checkpoint (#27721, @mlflow-app)
- [Tracking] Fix `from_huggingface` raising `StopIteration` for an empty dataset (#27725, @mlflow-app)
- [Tracing] Log step and batch progress in trace analytics migration `75868b020152` (#27693, @mlflow-app)
- [Tracking] Include column names and row count in the PolarsDataset digest (#27713, @starkhushi)
- [Scoring] Convert multi-column DataFrames to `list[dict]` for `list[dict[...]]` type-hinted pyfunc inputs (#27697, @mlflow-app)
- [Docs / Tracking] Make the basic-auth coverage guards check every registered route (#27679, @joelrobin18)
- [Tracing] Serialize NumPy arrays and scalars as JSON in `TraceJSONEncoder` (#27669, @mlflow-app)
- [Tracking] URL-quote artifact paths in `HttpArtifactRepository` request endpoints (#27667, @mlflow-app)
- [Tracing] Send OTLP spans to the tracking store from the sync exporter so DB-backed cost metrics work (#27543, @filip-urbanski)
- [Prompts] Preserve content parts, `None` content, and tool fields in `PromptVersion.format` for chat prompts (#27638, @mlflow-app)
- [Tracking] Fix `MlflowStorage` dropping trials and studies past the first 1000 runs (#27372, @Revinand)
- [Tracing] Treat spans with a remote parent as trace roots in the TypeScript tracing SDK (#27555, @mlflow-app)
- [Tracing] Capture 1-hour cache-creation tokens in Claude Code tracing (#27642, @anascherif)
- [Gateway] Reject caller-controlled credential selectors in gateway requests (#27559, @B-Step62)
- [Model Registry] Validate `version` before the archive query in `transition_model_version_stage` (#27622, @mlflow-app)
- [Tracing] Rethrow Databricks SDK auth errors as plain errors in `@mlflow/core` (#27646, @tanghaoji)
- [Tracing] Read `input_text` parts in Responses API request previews (#26994, @chrikrah)
- [Tracking] Don't mutate the user's `callbacks` list in `mlflow.paddle.autolog` (#27614, @mlflow-app)
- [Tracking] Include dict keys in `compute_numpy_digest` (#27612, @mlflow-app)
- [Evaluation] Import the evaluation harness lazily in `scorers/job.py` so job processes don't load litellm at startup (#27608, @mlflow-app)
- [Evaluation] Make `EvaluationResult.passed` check `quality_criteria` (#27602, @mlflow-app)
- [Tracking] Make `_log_model_metrics` duplicate fallback robust to concurrent commits and >100 keys (#27587, @mlflow-app)
- [Build / Tracing] Ship the WAL daemon inside @mlflow/claude-code (#27476, @filip-urbanski)
- [Tracing] Record Pydantic AI LLM span inputs after `before_model_request` hooks (e.g. `ProcessHistory`) (#27530, @mlflow-app)
- [Tracking] Return Optuna trials ordered by trial number in `MlflowStorage.get_all_trials` (#27540, @mlflow-app)
- [Tracking] Don't modify the user's `callbacks` list in `mlflow.keras.autolog` (#27536, @mlflow-app)
- [UI] Stop showing issues dismissed as "Not an issue" on a trace (#27248, @tanghaoji)
- [Gateway] Fix gateway missing API key error (#27483, @joelrobin18)
- [Tracking] Include string columns with missing values in `compute_pandas_digest` (#27521, @mlflow-app)
- [Evaluation] Include tool calls in DeepEval conversational turns (#27158, @JosueT1212)
- [Tracking] Fix MCP schema and conversion for click flag options (`BoolParamType`) (#27511, @mlflow-app)
- [Tracking] Fix `MlflowStorage` lookup of Optuna study names containing an apostrophe (#27513, @mlflow-app)
- [Evaluation / Tracing] Handle bare string blocks in LangChain list message content (#27361, @feiiiiii5)
- [Tracking] Release the validation connection before batch writes (#27388, @hartikainen)
- [Models] Convert image content parts in `to_chat_completions_input` instead of raising `KeyError` (#27308, @v0ropaev)
- [Tracking] Keep the last value for duplicate tag keys in `SqlAlchemyStore.create_run` (#27481, @mlflow-app)
- [Evaluation / Gateway] Propagate the authenticated user to issue detection, evaluation, and scorer jobs for Gateway judge auth (#27491, @mlflow-app)
- [Evaluation / Gateway] Preserve `tool_calls` and `tool_call_id` in SAP AI Core gateway template messages (#27514, @mlflow-app)
- [Tracing / Tracking] Warn on rejected OTLP trace export headers and return 400 for `FEATURE_DISABLED` (#27482, @mlflow-app)
- [Gateway / Tracing] Include `toolUsePromptTokenCount` in Gemini input tokens (#27484, @kriscon-db)
- [Tracking] Don't mutate the user's `callbacks` list in lightgbm/xgboost autolog (#27507, @mlflow-app)
- [Evaluation / Model Registry] Fix Databricks evaluation dataset sources not being registered in the dataset source registry (#27478, @mlflow-app)
- [Gateway] Handle tools without `description` or `parameters` in Anthropic and Gemini gateway adapters (#26538, @maharanay22)
- [Tracking] Replace deprecated `lazy="noload"` with `lazy="raise"` on `SqlMCPAccessEndpoint.resolved_version_rel` (#27467, @mlflow-app)
- [Tracing] Log OpenAI autolog trace when `chat.completions.stream()` is exited early (#27498, @mlflow-app)
- [Model Registry] Reject non-positive max_results in SqlAlchemyStore.search_registered_models (#27492, @JoeyTan21)
- [Evaluation / Gateway] Fix assistant gateway third party auth (#27076, @jeffreyheihei)
- [Tracking] Fix `IntegrityError` in `SqlAlchemyStore.create_run` with an empty `mlflow.runName` tag (#27465, @mlflow-app)
- [Tracking] Honor `DO_NOT_TRACK=1` as a telemetry opt-out (#27472, @mlflow-app)
- [Gateway] Fix `convert_message_to_mlflow_chat` crashes on list `tool_result` content, `redacted_thinking`, and unknown block types (#27437, @mlflow-app)
- [Gateway / Tracing] Preserve thinking blocks in streamed Anthropic passthrough trace aggregation (#27434, @mlflow-app)
- [UI] Clear trace comparison URL params when closing the V4 trace drawer (#27416, @mlflow-app)
- [UI] Hide create-workspace buttons on the home page for users who can't create workspaces (#27411, @mlflow-app)
- [Tracing] Suppress Pydantic serializer warnings in `TraceJSONEncoder` (#27423, @mlflow-app)
- [Tracking] Honor `0` for `MLFLOW_SQLALCHEMYSTORE_POOL_SIZE` and `MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW` (#27420, @mlflow-app)
- [Tracking] Fix `MlflowStorage.get_n_trials` ignoring the `states` filter (#27408, @mlflow-app)
- [Tracing] Derive missing per-span `total_tokens` when aggregating trace token usage (#27386, @mlflow-app)
- [Tracking] Store NaN logged-model metrics as NULL in `SqlAlchemyStore` instead of 0.0 (#27183, @mlflow-app)
- [Tracking] Allow EDIT to delete MCP server tags (#27065, @fruitstash)
- [Models / Tracking] Fix model config loading to always use UTF-8 encoding (#27008, @sayaksatpathi)
- [Evaluation / Tracking] Fix `add_dataset_to_experiments` binding str `experiment_id` against INTEGER column on PostgreSQL (psycopg v3) (#25521, @dineshyadav03)
- [Gateway] Alert on a budget crossing first observed by `backfill_spend` (#26077, @rhamzatov)

Documentation updates:

- [Tracing] Fix `update_current_trace` docstring: it warns and returns when there is no active trace (#28536, @mlflow-app)
- [Docs] Use "MLflow server" in GenAI docs (#28420, @joshuawong-db)
- [Docs] Add Docker Compose deployment guide to self-hosting docs (#28385, @joshuawong-db)
- [Docs / Evaluation] Document moving from labeling sessions to Databricks review queues (#28343, @aaronteo-db)
- [Docs / Tracking] Document automatic schema migration on startup and warn before migrating an existing database (#28273, @mlflow-app)
- [Docs / Scoring] Fix CSV `Content-Type` and document Parquet input in the local deployment docs (#28229, @mlflow-app)
- [Docs / Evaluation] Fix model evaluation guide examples and `custom_artifacts` `builtin_metrics` type (#28015, @mlflow-app)
- [Docs / Tracing / UI] Use `claude-sonnet-5-5` in Anthropic quickstart snippets and tracing docs (#27956, @mlflow-app)
- [Docs / Tracing] Document dynamic OTLP credentials via OpenTelemetry credential providers in `export.mdx` (#27613, @mlflow-app)

Small bug fixes and documentation updates:

#29279, #29278, #28865, #28830, #28826, #28818, #28757, #28692, #28437, #28010, #28357, #28276, #28105, #28009, #27724, #27714, #27596, @tanghaoji; #29111, @micheltuu; #29276, #29261, #29021, #28920, #28951, #28828, #28822, #28825, #28650, #28642, #28331, #28667, #28330, #28278, #28277, #28638, #28631, #28474, #28386, #28364, @joshuawong-db; #29268, #29211, #29145, #29144, #29143, #29142, #29141, #29140, #29138, #29137, #29136, #29135, #29134, #29130, #29128, #29127, #29126, #29125, #29124, #29108, #29119, #29106, #29102, #29101, #29100, #29098, #29095, #29080, #29078, #29072, #29071, #29070, #29067, #29066, #29064, #29060, #29057, #29056, #29055, #29051, #29049, #29045, #29041, #29040, #29039, #29037, #29036, #29035, #29034, #29033, #29032, #29031, #29030, #29029, #29028, #29027, #29024, #29020, #29011, #29008, #29006, #28978, #28971, #28959, #28968, #28966, #28964, #28961, #28954, #28937, #28887, #28888, #28882, #28863, #28862, #28861, #28838, #28837, #28836, #28835, #28834, #28833, #28831, #28829, #28820, #28815, #28813, #28811, #28809, #28808, #28807, #28806, #28805, #28804, #28803, #28793, #28792, #28787, #28785, #28784, #28779, #28775, #28773, #28748, #28740, #28731, #28730, #28723, #28729, #28728, #28722, #28709, #28697, #28696, #28695, #28649, #28665, #28578, #28688, #28664, #28648, #28593, #28590, #28566, #28535, #28523, #28520, #28493, #28484, #28482, #28481, #28471, #28450, #28438, #28435, #28434, #28433, #28432, #28430, #28427, #28428, #28416, #28406, #28402, #28397, #28400, #28398, #28396, #28395, #28393, #28392, #28391, #28390, #28369, #28368, #28367, #28365, #28340, #28342, #28339, #28335, #28333, #28332, #28322, #28324, #28320, #28319, #28318, #28313, #28258, #28257, #28207, #28199, #28196, #28193, #28182, #28180, #28176, #28173, #28172, #28143, #28085, #28084, #28055, #28049, #28048, #28046, #28030, #27990, #27978, #27958, #27955, #27924, #27914, #27904, #27813, #27338, #27830, #27788, #27775, #27680, #27710, #27598, #27585, #27573, #27572, #27525, @harupy; #29247, #29248, #29123, #28524, #28876, #28716, #28999, #29243, #29073, #28977, #28594, #28711, #28533, #28720, #28777, #28917, #29084, #29201, #29154, #29185, #29156, #29019, #29009, #28576, #28563, #28192, #28054, #28098, #28104, #28112, #28056, #28050, #28414, #27744, #27704, #27702, #27703, #27675, #27674, #27673, #27520, #27493, #27429, @B-Step62; #29104, #29065, #28948, #28934, #28885, #28795, #28801, #28753, #28747, #28743, #28727, #28725, #28708, #28705, #28376, #28301, #28300, #28304, #28268, #28267, #28242, #28240, #28215, #28070, #28096, #28069, #28018, #28029, #27995, #27968, #27960, #27932, #27931, #27919, #27824, #27741, #27689, #27553, #27427, @mlflow-app; #29058, @Ascott557; #29061, @uditauniyal; #28843, #28687, @linda-luo-db; #26005, @nbaliyan260; #25857, @David-Wu1119; #25838, @chenlichao; #28739, #28310, #27784, #27474, @dependabot; #28629, @rrioh; #28558, @MohamedO6; #28552, @andy-xu-db; #28174, #28171, #27686, #27633, @joelrobin18; #28296, @kalanos-rdq; #28323, @chriselli-dev; #28289, @tharun026; #28097, @JuanFKurucz; #28035, @itzzdev09; #27923, #27866, @aaronteo-db; #27913, #27912, #27906, #27905, #27899, #27756, #27749, #27715, #27717, #27707, #27700, #27696, #27685, #27684, #27683, #27670, #27616, #27650, #27627, #27606, #27605, #27604, #27603, #27600, #27595, #27594, #27591, #27583, #27582, #27581, #27579, #27578, #27577, #27575, #27568, #27565, #27566, #27564, #27563, #27562, #27561, #27550, #27549, #27546, #27544, #27542, #27539, #27533, #27531, #27503, #27500, #27501, #27499, #27464, #27460, #27459, #27453, #27452, #27435, @copilot-swe-agent; #27878, @prawalpokharel; #27748, #27649, @TomeHirata; #27537, @dheiver2; #27448, @CyberNativeAI; #27430, @erdogan-deniz; #27382, @a-gajam

## 3.18.2 (2026-12-16)

MLflow 3.18.2 is a patch release that fixes gateway judge and Spark UDF environment archive issues.

Bug fixes:

- [Evaluation / Gateway] Fix `gateway:/` judges with an explicit `base_url` failing when the tracking URI is a non-HTTP backend (#28919, @B-Step62)
- [Scoring] Fix `spark_udf` environment archive extraction when symlink targets contain `..` (#28625, @joshuawong-db)

## 3.13.1 (2026-12-16)

MLflow 3.13.1 is a patch release that includes bug fixes for Databricks runtime version parsing in `spark_udf`.

Bug fixes:

- [Scoring] Fix `mlflow.pyfunc.spark_udf` raising `InvalidVersion` on Databricks Serverless `{major}.x` runtime image strings (#28931, @joshuawong-db)
- [Scoring] Handle uncut `{major}.x` minor versions in `DatabricksRuntimeVersion.parse` (#28932, @joshuawong-db)

Small bug fixes and documentation updates:

#28945, #28946, @joshuawong-db

## 3.8.3 (2026-12-14)

MLflow 3.8.3 is a patch release that includes a bug fix for `spark_udf` environment packaging on Databricks Serverless.

Bug fixes:

- [Scoring] Avoid `..` symlinks in prebuilt `spark_udf` environment archives (#28816, @joshuawong-db)

Small bug fixes and documentation updates:

#28634, @joshuawong-db

## 3.12.2 (2026-12-14)

MLflow 3.12.2 is a patch release that fixes `spark_udf` environment archives being rejected on Databricks Serverless.

Bug fixes:

- [Scoring] Avoid `..` symlinks in prebuilt `spark_udf` environment archives (#28817, @joshuawong-db)

## 3.12.1 (2026-12-10)

MLflow 3.12.1 is a patch release that includes bug fixes for Databricks runtime version parsing and `spark_udf` environment packaging.

Bug fixes:

- [Scoring] Fix `mlflow.pyfunc.spark_udf` raising `InvalidVersion` on Databricks Serverless `{major}.x` runtime image strings (#28614, @joshuawong-db)
- [Scoring] Handle uncut `{major}.x` minor versions in `DatabricksRuntimeVersion.parse` (#28616, @joshuawong-db)
- [Scoring] Convert absolute symlinks to relative symlinks in `spark_udf` environment archives (#27315, @B-Step62)

Small bug fixes and documentation updates:

#28635, #28637, @joshuawong-db

## 3.8.2 (2026-12-10)

MLflow 3.8.2 is a patch release that includes bug fixes for Databricks runtime version parsing and `spark_udf` environment packaging.

Bug fixes:

- [Scoring] Fix `mlflow.pyfunc.spark_udf` raising `InvalidVersion` on Databricks Serverless `{major}.x` runtime image strings (#28613, @joshuawong-db)
- [Scoring] Handle uncut `{major}.x` minor versions in `DatabricksRuntimeVersion.parse` (#28615, @joshuawong-db)
- [Scoring] Convert absolute symlinks to relative symlinks in `spark_udf` environment archives (#27314, @B-Step62)

Small bug fixes and documentation updates:

#28627, @joshuawong-db

## 3.18.1 (2026-12-09)

MLflow 3.18.1 is a patch release that contains a minor feature enhancement, security and dependency compatibility fixes, and bug fixes.

Features:

- [Docs / Models] Add experimental `inference` argument to `log_model` to record whether a model can be batched (`inference.batchable`) (#28415, @shutingwang-db)

Bug fixes:

- [UI] Bump probe-image-size to 7.5.0 to fix CVE-2026-134164 (#28514, @hbelmiro)
- [UI] Bump papaparse to ^5.7.1 to fix CVE-2026-127056 (#28513, @hbelmiro)
- [Gateway / Scoring] Disable FastAPI native log telemetry in the pyfunc scoring server to fix 500s with `opentelemetry-api` 1.46.0 (#28445, @mlflow-app)
- [Tracing] Insert new traces in `request_id` order in `log_spans()` to avoid `trace_info_pk` deadlocks (#28426, @mlflow-app)
- [Gateway] Apply cross-origin request blocking to AI Gateway routes (#28388, @mlflow-app)
- [Server-infra] Keep the Assistant session directory private to the server user (#28411, @mlflow-app)
- [Evaluation / Gateway / Tracking] Improve gateway parsing and error-redaction efficiency (#28305, @HumairAK)
- [Evaluation / Tracking] Refuse trace DENY on the `issues/invoke` and `genai/evaluate/invoke` endpoints (#28291, @mlflow-app)
- [Scoring] Run `conda env create` without a shell when installing container model dependencies (#28286, @mlflow-app)
- [Tracing] Fix OTLP export dropping tagged root spans with opentelemetry-sdk >= 1.43 (#28166, @mlflow-app)
- [Model Registry] Reject backslashes in the host part of webhook URLs (#28150, @mlflow-app)
- [Docs / Evaluation] Validate serialized scorers in job API `submit_job` like the scorer invoke handlers (#28156, @mlflow-app)
- [Models / Scoring] Fix `_enforce_array` truncating strings with `None` elements on pandas 3 (#28114, @mlflow-app)
- [Tracking] Require experiment READ permission to attach an experiment's project directory in the Assistant `/message` route (#28071, @mlflow-app)
- [Tracing] Cap decompressed size of OTLP `/v1/traces` request bodies (#28060, @mlflow-app)
- [Gateway / Tracing] Resolve `mlflow-artifacts:` trace artifact URIs inside the tracking server (#27993, @mlflow-app)
- [Evaluation] Fix MemAlign embeddings on DSPy 3.5 by passing a LiteLLM-backed callable to `dspy.Embedder` (#27927, @smoorjani)
- [Models] Handle string pipeline `impl` in `build_flavor_config_from_local_checkpoint` for transformers 5.23 (#28001, @mlflow-app)
- [Models] Refuse Keras 2 H5/SavedModel models in `mlflow.tensorflow.load_model` when model code execution is disallowed (#27980, @mlflow-app)
- [UI] Only link http(s) URLs for git run sources in `Utils.getGitRepoUrl` / `getGitCommitUrl` (#27903, @mlflow-app)
- [Models] Honor `MLFLOW_ALLOW_MODEL_CODE_EXECUTION` when `mlflow.johnsnowlabs.load_model` starts a Spark session (#27907, @mlflow-app)
- [Tracing / Tracking] Require run `update` permission for `X-Mlflow-Run-Id` on `/v1/traces` in basic-auth (#27853, @mlflow-app)
- [Tracing] Fix negative trace cost for disjoint (Anthropic-style) cache token counts (#27820, @mlflow-app)
- [Gateway] Include `sagemaker_base_url` in gateway destination validation (#27780, @aaronteo-db)
- [Evaluation / Tracking] Validate region keys in third-party scorer `kwargs` (#27778, @aaronteo-db)
- [Evaluation / Tracking] Validate judge `inference_params` in serialized scorer payloads (#27763, @aaronteo-db)
- [Tracking] Require `USE` on the gateway secret an issue-detection schedule names (#27648, @tanghaoji)
- [Tracking] Fix `search_issues` trace count failing on SQL Server (error 8120) (#27698, @mlflow-app)
- [Tracking] Reject ambiguous Windows artifact paths in local storage (#27557, @B-Step62)
- [Tracking] Redact credentials in unsupported store URI errors (#27656, @B-Step62)
- [Gateway] Include `gigachat_auth_url` in gateway destination validation (#27558, @B-Step62)
- [Models / Scoring] Enforce `MLFLOW_ALLOW_MODEL_CODE_EXECUTION` before environment preparation (#27556, @B-Step62)
- [Gateway] Require workspace visibility for gateway budget policy reads (#27406, @joelrobin18)
- [Gateway] Validate region and endpoint settings in AI Gateway provider configs (#27508, @kriscon-db)
- [Docs / Tracking] Pin `paramiko<4` for SFTP artifact support (#27502, @copilot-swe-agent)
- [Docs / Model Registry / Prompts] Reject registered model/prompt delete while a named role has an exact-name allow grant on it (#27381, @kriscon-db)
- [Evaluation] Recognize the tracking server under any WSGI/ASGI server when confining custom scorers (#27473, @kriscon-db)

Small bug fixes and documentation updates:

#28475, @linda-luo-db; #27655, @HumairAK; #27657, @B-Step62; #27677, @mlflow-app

## 3.18.0 (2026-11-02)

MLflow 3.18.0 helps you reuse agent expertise, find regressions before shipping, and monitor quality in production.

### Major New Features

- **[Automatic Issue Detection](https://mlflow.org/docs/latest/genai/eval-monitor/ai-insights/detect-issues/)**: Turn recurring agent failures into issues you can investigate and fix. The dedicated Issues tab groups related problems and links findings to trace evidence; schedule detection to keep checking new traffic. (#27193, #26751, #26754, #26791, #26919, #26955, #26961, #26967, #27009, #27002, #27003, #27006, #27137, #27181, #27249, @tanghaoji; #27070, @B-Step62)
- **[Skill Registry](https://mlflow.org/docs/latest/genai/skill-registry/)**: Share your team's expertise across agents and projects with a central catalog of reusable skills. Discover existing skills and choose the version or alias to use in each agent. Experimental. (#26736, @mprahl; #26900, @bardenr; #27088, @Rohitkanithi)
- **[Revamped Evaluation and Trace Comparisons for Finding Regressions](https://mlflow.org/docs/latest/genai/eval-monitor/)**: Find the regressions hidden behind aggregate scores before you ship an agent update. The redesigned comparison UI takes you from score changes to the inputs, conversations, and trace steps behind them. An [experimental Python API](https://mlflow.org/docs/latest/genai/eval-monitor/comparing-evaluation-runs/) adds statistical comparisons to help distinguish improvements from noise. (#26991, #26733, #26739, #26740, #26770, #26771, #26782, #26783, #26784, #26927, #26799, #26803, #26808, #26868, #26880, #26889, #26896, #27011, #27014, #27015, @joshuawong-db; #27332, @filip-urbanski; #26396, @AbdulAliMamnun)
- **[Online Evaluation](https://mlflow.org/docs/latest/genai/eval-monitor/automatic-evaluations/)**: Catch production quality regressions with custom code-based checks that automatically assess new traces and multi-turn conversations as they arrive. Code-based online evaluation is experimental and requires a self-hosted server configured with [job containers](https://mlflow.org/docs/latest/self-hosting/job-containers/). (#26689, #26430, #26684, #26685, #26687, @kriscon-db)

### Breaking Changes

- [Tracking] Filter and sort `search_logged_models` metrics by the highest step, then latest timestamp, on SQL stores; apply `datasets` to both filtering and sorting (#27215, @agtzrubio)
- [Model Registry] Stop adding `registered_model_meta` to `models:/` downloads; custom readers should use the URI or Model Registry (#27173, @sunilmehta-si)
- [Tracking] Make MCP server version identity case-sensitive on MySQL and SQL Server; correct case-mismatched references before upgrading (#25920, @LobsterQBA)

**Database upgrade:** Back up the SQL backend and plan a maintenance window. Stop MLflow servers and other writers, run `mlflow db upgrade <database-url>` with MLflow 3.18.0, and restart on the new version. The MCP version migration checks MySQL and SQL Server references for exact-case matches and stops before its own schema changes if correction is required. On case-insensitive databases, registry and MCP permissions now use stored resource names. Re-save differently cased grants under the stored spelling. Follow the [database upgrade guidance](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/).

### Other Assorted Features & Improvements:

- [Evaluation / Tracing] Remove expired experimental status from UnityCatalog trace locations and Google ADK scorer APIs (#27379, @mlflow-app)
- [Docs / Evaluation / Gateway] Support Databricks System One models in custom and Guidelines judges (#27345, @B-Step62)
- [Docs / Models] Refuse model-supplied code with `MLFLOW_ALLOW_MODEL_CODE_EXECUTION=false`; deprecate `MLFLOW_ALLOW_PICKLE_DESERIALIZATION` while preserving its pickle-only behavior (#27000, @joshuawong-db)
- [UI] Add saved custom trace views to review queue focused review (#26913, @joshuawong-db)
- [Build] Add opt-in CPU and memory autoscaling to the Helm chart (#26888, @DrTuup)
- [Evaluation / Tracing / UI] Add GenAI journey overview (#26636, @B-Step62)
- [Docs / Evaluation] Add an experimental `quality_criteria` parameter to `mlflow.genai.evaluate` (#26471, @joshuawong-db)
- [Docs / Evaluation / Prompts / Tracking / UI] Support presigned artifact flows in the UI (#26268, @NeriCarcasci)
- [Docs / Tracking] Add presigned-only artifact server mode (#25513, @NeriCarcasci)
- [Evaluation / Tracing] Allow offline session scorers to select a hierarchical session level with `session_level` (#26443, @alkispoly-db)
- [Tracing] Allow `session_id` to be a list in `update_current_trace` and `tracing.context` to identify hierarchical sessions (#26413, @alkispoly-db)
- [Tracing / UI] Add `TraceAudio` to custom trace views (#26452, @chris-chieu)
- [Tracing / UI] Show OpenAI Decisions in the v2 trace viewer (#26577, @B-Step62)
- [Tracing] Trace OpenAI Decisions calls in TypeScript (#26576, @B-Step62)
- [Docs / Tracing / Tracking] Trace OpenAI Decisions calls in Python (#26575, @B-Step62)
- [UI] Allow resizing the experiment run Columns selector on desktop (#26313, @LockedThread)

Bug fixes:

- [UI] Scope `users/list` to the requested workspace (#27270, @a-gajam)
- [Gateway] Take the final input and cache token counts from Anthropic `message_delta` (#26908, @pcbeingused333)
- [Tracking] Create server-info `CapacityLimiter` lazily to support anyio < 4.2 (#27405, @mlflow-app)
- [Tracing] Upload attachments of spans in remote (distributed) traces (#27272, @vincedc)
- [Tracking] Validate storage account names in `wasbs://` URIs (#27396, @kriscon-db)
- [Docs / Tracking] Match IP-shaped allowed-host patterns only against IP addresses (#27384, @kriscon-db)
- [Docs / Model Registry / Prompts] Reject registered model/prompt rename onto a name where users already have direct grants (#27380, @kriscon-db)
- [Gateway] Route guardrail sanitization calls to the server's own address (#27383, @kriscon-db)
- [Model Registry / Prompts] Require the stored name spelling for admin registered model, prompt, and MCP server deletes (#27378, @kriscon-db)
- [Tracing] Skip LLM cost on `AGENT` spans at store time and record Strands cache tokens (#27371, @mlflow-app)
- [Docs / Model Registry / Prompts] Reject registered model/prompt rename while a named role has an exact-name grant on the old or new name (#27370, @mlflow-app)
- [Gateway / Tracing] Use prices from an explicitly set `MLFLOW_MODEL_CATALOG_URI` before litellm in trace cost calculation (#27369, @mlflow-app)
- [Evaluation] Fix `DeepEvalScorer` returning another row's results under concurrent scoring (#27368, @mlflow-app)
- [Gateway] Terminate AI Gateway streaming chat responses with `data: [DONE]` (#27340, @mlflow-app)
- [Tracking] Fix `compute_pandas_digest` failure on empty Arrow-backed string columns (#27359, @mlflow-app)
- [Tracking] Fix basic-auth `_find_validator` missing `GetWorkspace` validator for concrete workspace paths (#27355, @mlflow-app)
- [Evaluation] Fix `bedrock:/` judges without a trace raising `NotImplementedError` in `GatewayAdapter` (#27322, @mlflow-app)
- [Model Registry / Tracking] Don't resend `POST` writes that the server may have already processed (#27329, @kriscon-db)
- [UI] Stop timing an unfinished issue detection run against now (#27336, @tanghaoji)
- [Tracing] Restore CrewAI autologging with CrewAI 1.15.29, including individual native tool spans and correct parent spans (#27357, @B-Step62)
- [Build / Tracking] Retry artifact-server capability discovery after a transient failure instead of caching the failure for the session (#27335, @mlflow-app)
- [Tracing] Stream stored spans in the `log_spans` usage recompute (#27255, @rhamzatov)
- [Tracing] Record token usage for Groq embedding calls in `mlflow.groq.autolog` (#27294, @mlflow-app)
- [Model Registry / Tracking] Show server error codes and messages for 5xx responses in REST tracking and registry clients (#27304, @mlflow-app)
- [Scoring] Fix absolute symlinks in `spark_udf` environment archives (#26668, @B-Step62)
- [Tracing] Align trace id handling in `SqlAlchemyStore` with `FileStore` (#27311, @kriscon-db)
- [Tracing] Align `FileStore.start_trace` assessment handling with `SqlAlchemyStore` (#27309, @kriscon-db)
- [Tracing] Handle system trace tags consistently when traces are written (#27307, @kriscon-db)
- [UI] Send the Compare with AI prompt instead of only prefilling it (#27242, @joshuawong-db)
- [Tracing / Tracking] Fix FileStore trace path traversal (CVE-2026-53995) (#26842, @SaiTeja-Erukude)
- [Evaluation / Tracking] Reach the store, not the server, from the evaluate and detection jobs (#27256, @tanghaoji)
- [Model Registry / Prompts] Apply registry and MCP permissions to stored resource names on case-insensitive databases; re-save differently cased grants (#27230, @joshuawong-db)
- [Tracing] Price `databricks-` model names from the Databricks catalog even when a provider is set (#27282, @kriscon-db)
- [Gateway] Emit a named `error` event for Anthropic passthrough streaming failures (#25978, @rhamzatov)
- [Tracking] Preserve image DataFrames in `log_table` (#26936, @sushu0)
- [UI] Keep the role selector on assistant messages that users write in the Prompt Playground (#27271, @joelrobin18)
- [UI] Use the default icon colors for the traces toolbar view toggle and Display button (#27244, @joshuawong-db)
- [Evaluation] Keep a detection run open until its issues exist (#27227, @tanghaoji)
- [Evaluation / Gateway] Fix `gateway:/` judge guardrails in the server process (#27147, @joshuawong-db)
- [Evaluation / Tracing] Exclude Google ADK's synthetic merged-tools span from tool-call scoring and prevent DeepEval failures on parallel tool calls (#27269, @mlflow-app)
- [Evaluation] Link demo evaluation runs to their registered datasets (#27262, @joshuawong-db)
- [UI] Keep the Overview Detect Issues button clear of the scroll bar (#27245, @joshuawong-db)
- [Server-infra / Tracing] Stop `search_traces` promising a page behind a result set that ends evenly (#27260, @tanghaoji)
- [Tracking] Ignore `.` path segments when authorizing artifact proxy requests (#27229, @joshuawong-db)
- [Gateway] Refresh gateway budget policies from every workspace, not just the active one (#26074, @rhamzatov)
- [UI] Exclude issue references from trace drawer assessment counts (#27239, @joshuawong-db)
- [UI] Exclude issue detection runs from the eval run compare picker (#27237, @joshuawong-db)
- [Docs / Models] Respect `MLFLOW_ALLOW_MODEL_CODE_EXECUTION` when loading LlamaIndex settings (#27231, @joshuawong-db)
- [UI] Pass the API key to the sandboxed Codex CLI as `CODEX_API_KEY` (#27074, @kriscon-db)
- [UI] Make the eval run sidebar toggle opaque (#27243, @joshuawong-db)
- [Evaluation] Require admin to submit jobs through the generic jobs endpoint (#27228, @joshuawong-db)
- [Evaluation] Only construct `BuiltInScorer` subclasses when deserializing built-in scorers (#27035, @joshuawong-db)
- [UI] Draw a single divider between comparison header columns (#27238, @joshuawong-db)
- [Evaluation] Refresh the dataset profile and record count after `EvaluationDataset.delete_records()` (#27247, @mlflow-app)
- [Tracking] Fix Optuna study listing and loading when a study has trial runs (#27205, @mlflow-app)
- [Tracking] Fix proxied multipart artifact uploads for absolute and Windows local paths (#27194, @mlflow-app)
- [Model Registry] Raise from `register_model` when Databricks Model Serving can't serve the model (#27161, @erarpitagarwal)
- [Gateway] Fix AI Gateway Mistral reasoning-model responses by returning text without unsupported thinking chunks (#27145, @mlflow-app)
- [Tracking] Validate `roles/list` and `create_role` workspaces; use `sender_is_admin` in GraphQL (#27171, @a-gajam)
- [Tracking] Don't log the backend store URI after a `CASCADE` workspace delete (#27175, @a-gajam)
- [Tracing / Tracking] Add a seekable leading bound to the `spans` keyset in trace analytics migration `75868b020152` (#26710, @MatasVS)
- [Tracking] Preserve files named like their parent directory in proxied artifact listings and downloads (#27191, @mlflow-app)
- [UI] Stop pinning the Issues-tab evidence card's "Open trace", and drop a count it cannot know (#27226, @tanghaoji)
- [Model Registry] Fix webhook delivery on urllib3 1.x and skip session creation when no webhooks are registered (#27221, @mlflow-app)
- [Tracing / Tracking] Make `mlflow.openai.autolog()` and other flavor autologging work on mlflow-skinny without numpy and pandas (#27038, @joshuawong-db)
- [Build] Allow `pyarrow` 26 in core dependencies (#27216, @copilot-swe-agent)
- [Build] Refresh Docker base image to remove compromised CA trust (#27199, @copilot-swe-agent)
- [Model Registry / Prompts] Reject `*` as a registered model or prompt name when auth is enabled (#27202, @a-gajam)
- [Tracking] Authorize the run and logged model IDs that handlers act on (#27167, @joshuawong-db)
- [Tracing] Record refusal text in streamed TypeScript OpenAI chat traces (#27185, @mlflow-app)
- [Tracing] Include cache-read and cache-creation tokens in TypeScript Anthropic input and total token counts (#27188, @mlflow-app)
- [Evaluation] Allow `ConversationSimulator` goal checks with Anthropic models that reject non-default temperature (#27170, @mlflow-app)
- [Tracking] Preserve explicit `timestamp=0` in `mlflow.log_image` and `MlflowClient.log_image` (#27179, @mlflow-app)
- [Tracing] Keep trace writes inside the experiment they are logged to (#27168, @joshuawong-db)
- [Gateway] Validate Vertex AI location before building the request host (#27166, @joshuawong-db)
- [Tracking] Reject auth store values the database would refuse; stop leaking `IntegrityError` (#27160, @a-gajam)
- [Evaluation / Tracing] Use `gen_ai.tool.name` for tool-call scoring of Google ADK and other GenAI semantic-convention traces (#27157, @mlflow-app)
- [Tracing] Keep tool calls and `finish_reason` in streamed OpenAI chat traces (#26973, @pcbeingused333)
- [Evaluation] Fix `RetrievalRelevance` fanout accounting in the scorer rate limiter (#26499, @james-fletcher-db)
- [Gateway] Report Bedrock context-window and guardrail stop reasons as `length` and `content_filter` in AI Gateway (#27096, @mlflow-app)
- [UI] Fix review queue drawer notifications (#27028, @d0w)
- [Evaluation / Tracking] Refresh dataset digest, schema, and profile after `EvaluationDataset.merge_records()` (#27119, @mlflow-app)
- [Models / Projects] Restore packaged uv project environments without trying to install missing root-project sources (#27099, @mlflow-app)
- [Tracking] Read DELETE request params like the handlers do in basic-auth (#27132, @joshuawong-db)
- [Tracking] Validate model ids as single path components in `FileStore.log_outputs` (#27131, @joshuawong-db)
- [Tracing] Stop bound methods from exposing tool API keys in `mlflow.crewai` spans (#27130, @joshuawong-db)
- [Tracing] Skip credential attributes in `mlflow.smolagents` model spans (#27129, @joshuawong-db)
- [Tracking] Use the same run id in `upload_artifact_handler` as the permission check (#27128, @joshuawong-db)
- [Projects / Tracking] Preserve literal percent characters in SQLite tracking paths with SQLAlchemy 2.1 (#27102, @mlflow-app)
- [Tracing] Preserve the OTLP span kind in `Span.from_otel_proto`, `to_dict`, `from_dict` and `to_otel_proto` (#26949, @selimaytac)
- [Tracking] Use the client's tracking URI for run lookup in `MlflowClient.load_table()` (#27057, @mlflow-app)
- [Gateway] Map Gemini safety blocks to `content_filter` in the gateway (#27018, @astroknot-sheep)
- [Tracking] Preserve existing string and timestamp values when appending to JSON tables with `log_table` (#27061, @mlflow-app)
- [Tracing] Exclude potentially sensitive `extra_headers` and `headers` LM kwargs from DSPy autologging (#27067, @mlflow-app)
- [Tracing / Tracking] Block client writes to the `mlflow.artifactLocation` trace tag (#27031, @joshuawong-db)
- [Tracking] Ignore case when matching the reserved `workspaces/` artifact prefix (#27039, @joshuawong-db)
- [Tracking] Ignore case when classifying artifact proxy path tiers (#27037, @joshuawong-db)
- [Tracking] Strip the static prefix before matching public routes in `is_unprotected_route` (#27036, @joshuawong-db)
- [Scoring] Preserve nulls in optional boolean, string, and binary model-serving inputs (#27026, @mlflow-app)
- [Tracing] Keep traces for tools declared without parameter properties (#26974, @pcbeingused333)
- [Tracing] Keep traced string outputs that look like JSON as strings when logging spans to the SQL store (#26968, @r14dd)
- [Tracing / UI] Fix the span search crash on deeply nested traces and show OTel span cache tokens in the trace explorer (#26794, @joshuawong-db)
- [Tracking] Validate trace ids as single path components in `FileStore` (#26979, @tanghaoji)
- [Docs / Evaluation / Tracking] Match scorer names exactly on MySQL and SQL Server and reject registrations that differ only by case or accents (#26977, @kriscon-db)
- [Evaluation] Keep the result of a custom `@scorer` whose body is on the `def` line (#26972, @kriscon-db)
- [Tracing] Parallelize archived trace payload deletion in `SqlAlchemyStore` (#26985, @its-amann)
- [Models] Infer schemas for unnamed pandas Series with missing values instead of falling back to `AnyType` (#26998, @mlflow-app)
- [Gateway] Preserve Anthropic refusal and context-window stop reasons in AI Gateway chat responses (#26995, @mlflow-app)
- [Tracking] Fix MCP tool discovery to try matching endpoints in order (#26948, @dbasunag)
- [Docs / Evaluation / Model Registry / Tracking / UI] Fix presigned artifact transfer regressions (#26978, @mprahl)
- [Tracing] Record the final response and token usage for incomplete or failed OpenAI Responses streams (#26818, @mlflow-app)
- [Tracking] Apply permission grants to every spelling of an experiment ID (#26917, @kriscon-db)
- [Tracking] Set a job's workspace only for its thread in the Huey job consumer (#26963, @kriscon-db)
- [Evaluation] Refuse custom scorer jobs that the custom scorer backend cannot run (#26958, @kriscon-db)
- [Evaluation] Check the job executor backends when server processes start, and log a repeated online scoring scheduler failure once (#26879, @kriscon-db)
- [Tracing] Store traces with NUL-containing request or response previews on PostgreSQL by replacing NUL in the preview (#26966, @mlflow-app)
- [Tracing / UI] Render PydanticAI conversations once, in order, in the trace span view (#26937, @mlflow-app)
- [Tracking] Stop `mlflow server` when its job runner fails (#26878, @kriscon-db)
- [Evaluation] Reject a custom scorer whose source code is empty or cannot be read (#26872, @kriscon-db)
- [Evaluation / Tracking] Check scorer permissions on the online scoring config endpoints (#26877, @kriscon-db)
- [Evaluation] Use the stored JSON of a registered scorer in the invoke and evaluate handlers (#26874, @kriscon-db)
- [Tracking] Forward the output of local executor jobs to the server log (#26875, @kriscon-db)
- [Evaluation] Say when a job container ran out of memory (#26871, @kriscon-db)
- [Tracing] Preserve span link IDs during OTLP JSON ingestion in `otel_api.py` (#26940, @vatsalyd)
- [Tracking] Prefer MCP access endpoints over `server.json` remotes during tool refresh (#26719, @dbasunag)
- [Tracking] Accept the `attributes.` prefix in `search_experiments` filter strings (#26923, @Blacksujit)
- [Tracking] Prevent import-hook deadlocks during concurrent module imports (#26928, @mlflow-app)
- [Tracking] Log async tag and param batches of the same run in submission order (#26804, @maharanay22)
- [Docs / Evaluation / Tracing] Warn and keep traces when `mlflow.genai.evaluate` cannot resolve `mlflow.eval.requestId` (#26769, @chris-chieu)
- [Tracking / UI] Fix pagination for the experiment Issues tab (#26857, @tanghaoji)
- [Tracing] Return JSON OTLP responses for JSON-encoded requests to `/v1/traces` (#26853, @mlflow-app)
- [Tracking] Retry invalid Databricks host input during `mlflow.login()` and show the entered host in errors (#26886, @mlflow-app)
- [Tracking] Preserve literal paths in local SQLite tracking URIs (#26555, @copilot-swe-agent)
- [Gateway] Report Bedrock prompt cache tokens in gateway usage (#26835, @r14dd)
- [Tracking] Reject forwarded requests in the MLflow Assistant localhost gate (#26866, @tanghaoji)
- [Tracking] Require role identifiers in a request to agree in `_get_role_workspace_from_request` (#26864, @tanghaoji)
- [Models] Run the pickle guard before importing the artifact-named pickle module in `mlflow.pytorch` (#26863, @tanghaoji)
- [Gateway] Fix empty Bedrock AI Gateway chat responses for inference profile ARNs with API key auth (#26792, @kimnamu)
- [Evaluation] Accept NumPy scalar values returned by GenAI scorers (#26805, @maharanay22)
- [Tracing / UI] Count sessions in the Traces tab footer when grouping by session (#26408, @AbdulAliMamnun)
- [Evaluation / Prompts] Fix `format_prompt` replacing placeholders that appear inside variable values (#26807, @sayaksatpathi)
- [UI] Prevent stale artifact-image responses from replacing the current preview (#26829, @mlflow-app)
- [Gateway / UI] Fix Gateway Usage Logs filtering by the authenticated user (#26827, @mlflow-app)
- [Tracing] Preserve selected null-valued fields in trace CLI `--extract-fields` output (#26824, @mlflow-app)
- [Tracking] Load YAML artifacts written by `mlflow.log_dict` with `mlflow.artifacts.load_dict` (#26822, @mlflow-app)
- [Tracking] Require server opt-in before advertising proxied multipart transfers to clients (#26819, @mlflow-app)
- [Gateway] Number streamed Bedrock tool calls from 0 regardless of text blocks (#26526, @r14dd)
- [Evaluation] Report the underlying prediction error when `mlflow.genai.evaluate()` produces no trace (#26767, @mlflow-app)
- [Tracing] Fix `search_traces` ordering by `end_time` in the SQL store (#26761, @porkedchop)
- [Tracing / Tracking] Fix `strands`, `semantic_kernel` and `haystack` autolog exporting every span twice with a shared tracer provider (#26734, @LeviLong01)
- [Tracking] Preserve explicit `timestamp=0` in `mlflow.log_metric` and `mlflow.log_metrics` (#26765, @mlflow-app)
- [Tracking] Pad Azure block IDs in `AzureBlobArtifactRepository.create_multipart_upload` to a fixed length (#26756, @github-actions)
- [UI] Refresh the datasets list after creating a dataset (#26682, @github-actions)
- [Gateway] Include Gemini thinking tokens in Gateway output usage (#26746, @copilot-swe-agent)
- [Tracing] Count Gemini `thoughts_token_count` as output tokens in `mlflow.gemini.autolog` (#26744, @github-actions)
- [UI] Keep separate bars for same-named runs in bar chart image export (#26732, @github-actions)
- [Models] Handle `None` default for datetime `ParamSpec` in `to_dict` (#26729, @anishmehta24)
- [Evaluation] Don't modify the caller's records in `EvaluationDataset.merge_records` (#26730, @anishmehta24)
- [Evaluation / UI] Normalize dataset list timestamps in `useDatasetsPageQuery` (#26721, @copilot-swe-agent)
- [UI] Respect `MLFLOW_DISABLE_TELEMETRY` in the UI banner and settings (#26699, @copilot-swe-agent)
- [Evaluation] Pass trace inputs and outputs to custom scorers that the server runs (#26690, @kriscon-db)
- [Tracing] Fix `mlflow.openai.autolog()` tracing for streams closed early (#26667, @copilot-swe-agent)
- [Build] Build development Assistant sandbox fallback images from the server's source and show failed build output (#26536, @kriscon-db)
- [Tracing / UI] Restore `View All` for time-filtered OSS traces (#26593, @B-Step62)
- [Tracking] Use `re.fullmatch` in name/ID validators to reject trailing newlines (#26485, @kayzenline)
- [UI] Disable experiments Delete button when no checked experiment is in the current list (#26677, @github-actions)
- [Scoring] Preserve datetime values in `Array(datetime)` prediction inputs (#26671, @copilot-swe-agent)
- [Gateway] Fix nested object `properties` being stripped from function tool schemas (#26646, @aaronteo-db)
- [Prompts / UI] Reset prompts list pagination when the search filter changes (#26665, @github-actions)
- [UI] Reset sidebar experiment menu when returning to the experiments list (#26661, @github-actions)
- [UI] Fix unreadable explanatory text in `RegisterModelForm` in dark mode (#26652, @github-actions)
- [Evaluation / UI] Improve evaluation score-change indicators in dark mode (#26645, @copilot-swe-agent)
- [Evaluation] Accept all NumPy integer dtypes for document IDs in retriever metrics (#26643, @aaronteo-db)
- [UI] Show zero input/output token counts with their labels in `TokensCell` hover card (#26642, @github-actions)
- [UI] Use theme border color for chat session metrics divider in dark mode (#26640, @github-actions)
- [Tracing] Export list-form OpenAI system message content to `gen_ai.system_instructions` (#26470, @Zhuoxi2000)
- [Gateway] Join all text parts in `GeminiAdapter` responses (#26446, @r14dd)
- [UI] Clear stale error in `ShowArtifactTextView` when loading a new artifact (#26631, @github-actions)
- [UI] Fix audio artifact preview for logged models in `ShowArtifactAudioView` (#26626, @github-actions)
- [Tracking] Accept lowercase comparators in `search_experiments` for SQL stores (#26619, @github-actions)
- [UI] Fix boolean values rendering as empty cells in CSV artifact preview (#26622, @github-actions)
- [Tracing] Fix `@mlflow.trace` recording `self` in span inputs for falsy instances (#26617, @github-actions)
- [Docs / Gateway] Fix Gemini gateway routing to honor `api_base` (#26594, @copilot-swe-agent)
- [Model Registry] Reject unsupported null filters in `search_registered_models` and `search_model_versions` (#26600, @copilot-swe-agent)
- [Evaluation] Report unparsable judge scores as errors in `TruLensScorer` (#26574, @copilot-swe-agent)
- [Gateway] Fix `parallel_tool_calls` translation for Anthropic and Vertex Claude (#26523, @copilot-swe-agent)
- [Models / Scoring] Fix tensor schema enforcement for non-default `DataFrame` indexes (#26462, @aswanth-07)
- [Tracing / UI] Improve framework icon contrast in `LogTracesDrawer` dark mode (#26563, @copilot-swe-agent)
- [UI] Fix tool charts showing numbers instead of dates for a tool named `timestamp` (#26549, @copilot-swe-agent)
- [Gateway / Tracing / Tracking] Honor `--static-prefix` in server job tracking URIs (#26546, @copilot-swe-agent)
- [Tracking] Reject whitespace-only experiment names (#26362, @palindromeRice)
- [Tracing / Tracking] Fix `_create_table` headers for empty CLI results (#26503, @BlueRaddish)
- [Scoring] Fix `dump_input_data` serialization of dict inputs (#26519, @copilot-swe-agent)
- [Tracing] Fix cache-inclusive token totals in `mlflow.claude_code` (#26510, @B-Step62)
- [Tracking] Fix `search_logged_models` status filters never matching on SQL store (#26512, @copilot-swe-agent)
- [Evaluation] Fix multipart response extraction in `parse_outputs_to_str` (#26451, @james-fletcher-db)
- [Gateway] Propagate token usage in Mistral gateway streaming responses (#26440, @maharanay22)
- [Gateway] Normalize list `delta.content` in Databricks gateway streaming (#26439, @maharanay22)

Documentation updates:

- [Docs] Add Flue tracing integration guide (#27374, @B-Step62)
- [Docs / Tracing] Add Cloudflare Agents tracing integration guide (#27347, @B-Step62)
- [Docs / Evaluation / Tracing] Document distributed tracing for remote agent evaluation (#27316, @B-Step62)
- [Docs / Evaluation] Add a consistency example with repeated runs to the evaluation examples page (#27030, @ashwingadhave)
- [Docs] Refresh automatic issue detection documentation (#27297, @tanghaoji)
- [Build / Docs] Document stacked PR guidance in `CLAUDE.md` (#26957, @copilot-swe-agent)
- [Docs] Add Skill Registry user documentation (#26806, @bardenr)
- [Docs / Evaluation] Document experimental Docker job-container setup, limits, and operation for automatic code-based scoring (#26691, @kriscon-db)
- [Docs] Add hot-reload guidance for frontend fix verification (#26633, @copilot-swe-agent)

Small bug fixes and documentation updates:

#27428, #27352, #27351, #27278, @B-Step62; #27421, #27414, #27413, #27412, #27410, #27404, #27403, #27402, #27400, #27398, #27397, #27367, #27365, #27360, #27333, #27330, #27328, #27327, #27325, #27320, #27306, #27305, #27289, #27279, #27277, #27276, #27265, #27254, #27232, #27211, #27224, #27223, #27222, #27217, #27218, #27197, #27198, #27187, #27184, #27182, #27180, #27163, #27144, #27136, #27114, #27111, #27109, #27108, #27107, #27106, #27104, #27097, #27091, #27090, #27089, #27084, #27083, #27081, #27079, #27078, #27077, #27058, #27050, #27047, #27045, #27033, #27032, #27020, #27024, #27023, #27016, #26962, #26951, #26938, #26931, #26932, #26930, #26891, #26881, #26876, #26870, #26865, #26862, #26861, #26843, #26832, #26830, #26825, #26820, #26772, #26776, #26763, #26760, #26752, #26750, #26737, #26735, #26728, #26727, #26725, #26666, #26688, #26686, #26683, #26679, #26678, #26673, #26662, #26658, #26653, #26650, #26649, #26629, #26628, #26620, #26623, #26603, #26602, #26599, #26592, #26583, #26565, #26562, #26553, #26552, #26472, #26540, #26511, #26528, #26522, #26515, #26513, #26505, #26506, #26501, #26500, #26492, #26490, #26487, #26488, #26486, #26479, #26466, #26465, #26469, @copilot-swe-agent; #27399, #27312, #27293, #27302, #27246, #27235, #27069, #26867, #26960, #25307, #26718, #26708, #25851, #25847, #26701, #25844, #25843, #25842, #25841, #26588, #26589, @kriscon-db; #27376, @erdogan-deniz; #27394, #27393, #27350, #27326, #27113, @mlflow-app; #27377, #26748, @dependabot; #27364, #27366, #27259, #27313, #27041, #26981, #27017, #26983, #26906, #26885, #26514, #26476, #26467, @tanghaoji; #27165, #27040, #27148, #26912, #27034, #27029, #26993, #26952, #26789, #26920, #26779, #26707, #26461, @joshuawong-db; #27298, @v0ropaev; #26894, @Aditya-kumar-yadav; #27296, @davanstrien; #26090, @dbasunag; #27105, @Sonica-B; #27149, @Avicennasis; #26634, #26613, @shaikn6; #27135, #27143, #27021, #27013, #26953, #26905, #26796, #26598, #26541, #26352, @harupy; #27159, @smoorjani; #26901, #27027, #26768, @mprahl; #26946, @nananosirova; #26929, @Blacksujit; #26860, @alleyxd; #26850, #26632, @aaronteo-db; #26694, @Dedalo314

## 3.17.2 (2026-10-20)

MLflow 3.17.2 is a patch release that contains a minor feature enhancement and bug fixes.

Features:

- [Evaluation] Record dataset, scorer, and agent lineage on `mlflow.genai.evaluate` runs (#26543, @joshuawong-db)

Bug fixes:

- [Tracking] Reseed sampler and forward batch settings on `MlflowSparkStudy` executors (#26714, @iyashk)
- [Tracking] Fix `MlflowStorage` marking Optuna trials finished before their values are saved (#26713, @iyashk)

## 3.17.1 (2026-10-13)

MLflow 3.17.1 is a patch release that contains some minor feature enhancements, bug fixes, and documentation updates.

Features:

- [Docs / Evaluation] Support Decision API in `make_judge()` (#26578, @B-Step62)
- [Evaluation] Add `mlflow.genai.databricks.review_queues` for managing review queues on Databricks (#26414, @harupy)

Bug fixes:

- [Tracing] Fix Claude Code OTel trace rendering in the MLflow UI (#26547, @joshuawong-db)
- [Evaluation] Load latest Databricks scorers from the scheduled-scorers REST config so feedback records the scorer version (#26542, @joshuawong-db)

Small bug fixes and documentation updates:

#26680, @joshuawong-db; #26584, @copilot-swe-agent; #26705, @kriscon-db

## 3.17.0 (2026-10-06)

MLflow 3.17.0 includes several major features and improvements.

### Major New Features

- **[Jev Decisions Across Evaluation, Gateway, and Tracing](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/custom-judges/typesafe/)**: Use TypeSafe models in built-in scorers and custom judges with typed Boolean or categorical feedback. (#26100, @B-Step62)
- **[Fine-Grained Permissions for Shared Resources](https://mlflow.org/docs/latest/self-hosting/security/role-based-access-control/#sub-resource-tiers)**: Control access to contained resource types, including runs, traces, and versions, with wildcard grants and explicit DENY. (#26157, @rrrkharse)
- **[Faster Analytics for Large Trace Datasets](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/#trace-analytics-daily-rollups)**: Reduce SQL analytics query overhead with opt-in daily summaries and raw-query fallback. (#25991, @HumairAK)
- **[Clearer Evaluation Results](https://mlflow.org/docs/latest/genai/datasets/)**: Associate aggregate logged-model evaluation metrics with the managed dataset that produced them. (#25927, @joshuawong-db)
- **[Assistant Improvements for Shared Servers](https://mlflow.org/docs/latest/genai/getting-started/try-assistant/)**: Keep saved conversations scoped to the signed-in user and reset the active session when accounts change. (#26009, @kriscon-db)

**Database upgrade:** SQL-backed servers require a coordinated schema upgrade with all writers stopped and a restorable backup, even when daily rollups remain disabled. Run `mlflow db upgrade <database-url>` before restarting all replicas on the new MLflow version. Mixed-version rolling upgrades are not supported. Follow the [database upgrade instructions](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/#upgrading-a-database-with-trace-analytics-data).

### Other Assorted Features & Improvements:

- [Tracing / UI] Add rich rendering for TypeSafe System One traces (#26276, @B-Step62)
- [Build] Show issue-triage progress in a GitHub issue comment (#26454, @copilot-swe-agent)
- [Docs / Evaluation] Allow custom `base_url` for direct TypeSafe judges (#26445, @B-Step62)
- [Docs / Gateway] Allow custom `typesafe_api_base` for TypeSafe Gateway endpoints (#26442, @B-Step62)
- [Evaluation / Tracking] Support `name IN (...)` filters for evaluation-dataset search (#26374, @HumairAK)
- [Docs / Evaluation / Gateway / UI] Support TypeSafe and OpenRouter Jev judges through Gateway System One (#26243, @joshuawong-db)
- [Build / Docs / Tracing / Tracking] Add `@mlflow/typesafe` tracing integration for TypeSafe AI (#26342, @B-Step62)
- [Build / Docs] Publish Helm charts after stable release images (#26064, @joshuawong-db)
- [Tracing / UI] Add `TraceImage` to custom trace views (#26297, @chris-chieu)
- [Tracing] Simplify tracing setup defaults in `setup.sh` (#26341, @B-Step62)
- [Build / Docs / Tracing / Tracking] Add TypeSafe SDK autologging support (#26129, @B-Step62)
- [Tracing / Tracking] Expose OTLP ingestion metrics for Prometheus (#25192, @ashtarkb)
- [Tracing] Compute LLM trace costs client-side for SageMaker tracking (#26178, @B-Step62)
- [Model Registry / Models] Add `uc_model_service` UC model-version dependency support (#26140, @TomeHirata)
- [Models] Add `DatabricksUCModelService` resource type (#26137, @TomeHirata)
- [Docs / Tracing / Tracking] Maintain SQL trace analytics daily rollups (#25489, @NeriCarcasci)
- [Docs / Tracing / Tracking] Serve trace analytics reads from opt-in SQL daily rollups (#25239, @NeriCarcasci)
- [Gateway / UI] Add TypeSafe Jev support to the AI Gateway (#26048, @xq-yin)
- [Tracking] Support `order_by` in `search_prompts()` across the client, fluent, and GenAI APIs (#25967, @avanish-garg)
- [Docs / Gateway] Add OpenAI-compatible model discovery to the MLflow Gateway (#25940, @RussellLuo)
- [Gateway] Add Anthropic Messages passthrough to `AmazonBedrockProvider` (#25863, @rhamzatov)
- [Tracking] Support logged model artifacts in the `createPresignedUploadUrl` endpoint (#24765, @henishborad)
- [Tracking] Add `mlflow.restore_experiment()` and `mlflow.restore_run()` to the fluent API (#25852, @avanish-garg)
- [Build] Configure topology spread constraints in the Helm chart (#25778, @daanknoope)
- [Docs / Tracing] Add source metadata to TypeScript agent traces (#25825, @B-Step62)
- [Model Registry / UI] Add a source logged model link to the model version page (#25727, @rrioh)
- [Build / Docs] `charts`: Expose Helm liveness/readiness/startup probes as configuration variables (#25560, @creater29)
- [Gateway / UI] Allow administrators to disable AI Gateway with `MLFLOW_ENABLE_AI_GATEWAY` (#25236, @DaoDaoNoCode)
- [UI] Add dataset ID to UI (#25234, @janald99)
- [Tracing] Add first-class span description support to `@mlflow.trace` and `mlflow.start_span` (#25548, @Rohitkanithi)

Bug fixes:

- [Evaluation] Use the baseline's magnitude in min_relative_change checks (#26252, @mavericksea-ai)
- [UI] Support wrapped MCP registry server definitions (#25764, @mprahl)
- [Tracing / Tracking] Fix decimal metric sums and reduce SQL trace query and rollup overhead (#26369, @HumairAK)
- [Evaluation] Fix `EvaluationDataset` hashing for list-valued targets and predictions (#26433, @LE0-Lin)
- [Tracking] Fix MCP server `version` filters rewriting quoted values (#26423, @Amazinghorseli)
- [Tracing] Use `response` key for `tool_call_response` parts in GenAI semconv export (#26360, @Zhuoxi2000)
- [Models] Add `MLFLOW_ALLOW_PICKLE_DESERIALIZATION` guard to `mlflow.paddle` flavor (#26428, @aaronteo-db)
- [Tracing] Support `copy.deepcopy` and `pickle` on Span, LazySpan, and Trace (#26307, @Rohitkanithi)
- [Tracing / UI] Rename trace assessment filter to feedback (#26415, @B-Step62)
- [Evaluation / Gateway] Confine custom scorer code execution to the job executor (#26225, @kriscon-db)
- [Gateway] Return 422 for an unmatched `tool_call_id` in `GeminiAdapter` (#26253, @codechrl)
- [Tracing] Keep tool and agent names on GenAI semconv `execute_tool` and `invoke_agent` spans (#26394, @chrikrah)
- [Gateway] Report `finish_reason` `tool_calls` for Anthropic and Gemini tool calls (#26390, @r14dd)
- [Tracing / UI] Fix "Copy link to trace" URL dropping the `#` hash route (#26378, @aaronteo-db)
- [Evaluation] Fix `_strip_markdown_code_blocks` for single-line and glued closing code fences (#26332, @lets-order-some-fries)
- [Tracking] Fix `server_name` filters for MCP access endpoints (#26327, @Amazinghorseli)
- [Evaluation] Fix hashing of nested variable-length arrays (#26311, @gohil-gaurav)
- [Tracing] Fix Bedrock autolog crashing stream loops on non-Anthropic `invoke_model_with_response_stream` chunks and GPT-6 `redactedContent` reasoning (#26346, @kimnamu)
- [Model Registry] Fix `@latest` alias not resolving to the highest model version (#26291, @CTWalk)
- [Tracking] Fix `MlflowStorage.set_trial_state_values` WAITING trial transitions (#25945, @CoralGarden52)
- [Tracking] Keep server-info responsive when shared WSGI thread pool is exhausted (#26267, @sduvvuri1603)
- [Gateway] Honor `tool_choice` in Gemini and Vertex AI gateway requests (#26300, @Vaishnavi220506)
- [Gateway] Fix parallel tool call indices in Anthropic streaming (#26269, @r14dd)
- [Gateway] Fix parallel tool call indices in Gemini and LiteLLM streaming (#26270, @r14dd)
- [Tracking] Honor `MLFLOW_S3_IGNORE_TLS` in multipart artifact download (#26004, @Anurag-M1)
- [Tracking] Read `load_text` and `load_dict` artifacts as UTF-8 (#26265, @ppcvote)
- [Models] Make schema `_merge` with `AnyType` order-independent (#26260, @JoeyTan21)
- [UI] Fix Parallel Coordinates metric label contrast on Compare Runs (#26275, @Taj010)
- [Tracing] Fix `llama_index` traces during deferred streaming (#26293, @B-Step62)
- [Tracing] End OpenAI autolog stream span with `ERROR` status when the stream raises mid-iteration (#26305, @iamhuman-cheolheelee)
- [Tracing] Handle OpenAI streams that yield no chunks in autolog (#26283, @iamhuman-cheolheelee)
- [Build / Tracking] Fix psycopg3 packaging in the `db` extra (#26271, @abligail)
- [Build / Tracking] Add psycopg3 to the `db` extra for SQLAlchemy 2.1 compatibility (#26239, @kriscon-db)
- [Tracking] Accept lowercase `like`, `ilike` and `in` in `search_logged_models` filters (#26249, @SajalDevX)
- [Tracing] Support MLFLOW_TRACE_LOCATION in TypeScript tracing and OpenCode (#23772, @B-Step62)
- [Tracing] Fix Windows trace user attribution (#26221, @joshuawong-db)
- [UI] Fix dataset navigation highlighting on detail pages (#26187, @DaoDaoNoCode)
- [Gateway / Tracing / Tracking] Raise invalid-parameter errors for SQLAlchemy experiment ID parsing (#26223, @joshuawong-db)
- [Tracing] Raise helpful AttributeError on Span.get() access (#26165, @Rohitkanithi)
- [Tracing / Tracking] Fix `trace.text` search missing non-ASCII span content (#26130, @pablo-legeren)
- [Gateway] Group parallel tool call results into one user turn in `GeminiAdapter` (#26001, @rhamzatov)
- [Tracing] Propagate session metadata to TypeScript UC root spans (#26209, @B-Step62)
- [Tracing] Strip spaces around `--trace-ids` entries in `mlflow traces delete` (#26204, @breken-ai)
- [Tracking] Stop a metric filter from shrinking `search_logged_models` pages (#26057, @lazarevtill)
- [Gateway] Handle mixed text and `functionCall` parts in `GeminiAdapter` (#26109, @r14dd)
- [Tracing] Strip spaces around `--order-by` entries in `mlflow traces search` (#26192, @breken-ai)
- [Evaluation / Tracking] Fix numeric attribute parsing in `SearchUtils` (#26180, @B-Step62)
- [Evaluation / Tracing] `calculate_trace_filter_correlation` binds integer experiment IDs (#26179, @B-Step62)
- [Tracing] Propagate trace context in `mistral` and `groq` autologging (#26177, @B-Step62)
- [Tracking] Eagerly load tags, params and metrics in `search_logged_models` (#25983, @lazarevtill)
- [Gateway] Evaluate a budget window only against the policy version that defined it (#26075, @rhamzatov)
- [Tracing / Tracking] Add `trace_id` property and fix `__repr__` on `Trace` (#26007, @Rohitkanithi)
- [Evaluation] Fix loading `@scorer` functions whose signature contains parentheses (#26172, @anishmehta24)
- [Model Registry] Remove stale aliases when deleting model versions (#26173, @copilot-swe-agent)
- [Tracing] Fix span status description when `record_exception` is given a string (#26171, @anishmehta24)
- [Evaluation] Fix `ndcg_at_k` document ID collisions (#26041, @kadyrbekovhamit-cyber)
- [Evaluation] Validate deduplication group references in issue discovery (#26082, @vb-dbrks)
- [Model Registry / Tracking] Coerce numeric SQL search filter values for psycopg v3 (#26170, @copilot-swe-agent)
- [Docs / Models] Preserve backward-compatible serialization defaults for Databricks (#25992, @B-Step62)
- [Models] Use cloudpickle for sklearn models nested in SHAP explainers (#26138, @B-Step62)
- [Tracing] Make bundled model cost lookup deterministic (#26154, @copilot-swe-agent)
- [Tracing] Raise helpful TypeError on Span subscript access (#26008, @Rohitkanithi)
- [Model Registry] Validate `CreateModelVersion` sources against declared resources (#26037, @joshuawong-db)
- [Tracing] Avoid duplicate MlflowLangchainTracer registration in LangGraph lifecycle callbacks (#26136, @AbdulAliMamnun)
- [UI] Fix the MLflow UI hanging forever when `navigator.onLine` is false (#25961, @nrhys2005)
- [Gateway] Add support for LiteLLM's `responses` model mode in the catalog sync (#26095, @TomeHirata)
- [Tracking] Fix health probes auth bypass when static prefix applied (#25114, @adrianAzoitei)
- [Scoring] Preserve inherited fields in nested `dataclass` signatures (#26071, @HaokaiDing)
- [Tracing / UI] Fix duplicate top-level trace chat messages (#26097, @joshuawong-db)
- [Tracking] Fix MSSQL label schema boolean predicate (#26093, @joshuawong-db)
- [Tracing / UI] Fix precision loss for large numeric-string span attributes in trace explorer (#25219, @vpirhach)
- [Tracing / UI] Support OpenInference request and response model-name attributes (#26047, @xq-yin)
- [Prompts] Scope prompt cache entries by registry (#26066, @joshuawong-db)
- [Gateway] Fix gateway request authorization parsing (#25937, @joshuawong-db)
- [Tracking / UI] Treat .ipynb notebooks as text/plain in artifact preview (#25829, @harshal-paltse)
- [UI] Time out the `server-info` request instead of hanging the UI (#26027, @nrhys2005)
- [Gateway] Preserve the upstream error message in `send_stream_request` (#26036, @rhamzatov)
- [Tracking] Fix Azure multipart uploads with `DefaultAzureCredential` (#26031, @joshuawong-db)
- [Tracing] Fix Claude Code usage spans for tool calls (#25931, @joshuawong-db)
- [Models] Suppress import warnings from `mlflow.types.responses` (#26033, @joshuawong-db)
- [Tracking] Fix NaN metrics matching numeric search filters in `SqlAlchemyStore` (#25802, @2sumtech)
- [Model Registry / Tracking] Refuse to connect to client-named artifact hosts outside the default artifact root (GHSA-mr9f-g8qf-4w4j) (#25891, @tanghaoji)
- [Gateway / Tracking] Reject conflicting protobuf field spellings in request bodies (GHSA-3g8m-hm3x-gh2r) (#25869, @tanghaoji)
- [Evaluation / Tracking] Bind `trace_ids` to the authorized experiment on `issues/invoke` and `genai/evaluate/invoke` (#25873, @tanghaoji)
- [Evaluation] Fix positional Series alignment in `eval_results_table` (#25799, @Pdevadiga45)
- [UI] Filter assessment metrics by logged model (#25928, @joshuawong-db)
- [Tracking] Fix logged model metric order pagination (#25935, @joshuawong-db)
- [Tracking] Reject scheme-less relative workspace `default_artifact_root` (#25700, @KR-Ravindra)
- [UI] Reduce unsolicited MLflow Assistant response padding (#25925, @joshuawong-db)
- [Evaluation / Tracking] Match third-party scorer modules exactly instead of by package prefix (GHSA-26p8-2jq9-3vq9) (#25906, @tanghaoji)
- [Model Registry / Tracking] Filter nested `run.modelVersions` GraphQL field by registered-model permission (GHSA-f253-vggg-rwh8) (#25905, @tanghaoji)
- [Tracking] Scope native FastAPI `/jobs/search` to the caller under basic-auth (GHSA-9pch-m9gq-c25q) (#25899, @tanghaoji)
- [Gateway / Tracking] Gate `CreateGatewaySecret` on the workspace create grant in basic-auth (#25895, @tanghaoji)
- [Model Registry / Tracking] Authorize CreateModelVersion camelCase `runId`/`modelId` aliases in basic-auth (GHSA-442c-p479-46xg) (#25892, @tanghaoji)
- [Evaluation / Tracking] Reject egress-steering kwargs in third-party scorer payloads (GHSA-2wqp-q3c6-ccj5) (#25890, @tanghaoji)
- [Gateway] Handle non-JSON tool message content in the Gemini gateway adapter (#25868, @rhamzatov)
- [Tracking] Use `_bulk_upsert` in `set_logged_model_tags` for SQLite, PostgreSQL, and MySQL (#25862, @rautaditya2606)
- [Evaluation / Tracing] Add Databricks tracking URI guardrail to mlflow.genai.review_queues (#25879, @kishor-rkrishnan)
- [Model Registry / Prompts] Reject schemeless path sources for prompt model versions in `_create_model_version` (#25870, @tanghaoji)
- [Tracing / Tracking] Redact tracking URI credentials in the `mlflow-artifacts` scheme error (GHSA-c8c4-r4p8-p4m4) (#25874, @tanghaoji)
- [Gateway] Fix Gemini `thoughtSignature` placement in AI Gateway adapter (#25865, @aytero)
- [Tracing / Tracking] Sanitize CrewAI LLM credentials from `mlflow.crewai.autolog` spans (GHSA-j7qq-vr8c-xvw3) (#25845, @tanghaoji)
- [Gateway] Post Vertex AI MaaS raw proxy requests to the `/endpoints/openapi` base URL (#25834, @rhamzatov)
- [Models] Validate `pt2` archives when `MLFLOW_ALLOW_PICKLE_DESERIALIZATION` is disabled (#25849, @tanghaoji)
- [Gateway] Add `vertex_anthropic_betas` to control `anthropic-beta` forwarding for Claude on Vertex AI (#25835, @rhamzatov)
- [Gateway / Tracking] Require USE on the gateway secret for `issues/invoke` (GHSA-2m86-c5q7-rxgr) (#25848, @tanghaoji)
- [Gateway] Forward `VertexAIProvider` passthrough and proxy routes to its Claude/MaaS delegates (#25833, @rhamzatov)
- [Docs / Gateway] Validate gateway secret `api_base` to prevent SSRF (GHSA-h7x2-h6g9-p789) (#25761, @tanghaoji)
- [Tracking] Bound `_hard_delete_run` memory with bulk deletes (#25773, @dyld-w)
- [Tracing] Fix Codex authentication with `databricks://<profile>` (#25823, @B-Step62)
- [Tracing] Honor `CODEX_HOME` when locating Codex transcripts (#25822, @B-Step62)
- [Evaluation / Gateway / Tracking] Fix `ScorerVersion` experiment ID type after REST hydration (#25768, @CoralGarden52)
- [Tracking] Roll back the experiment when trace-location linking fails in `create_experiment` (#25604, @adamgurary)
- [Gateway] Map `top_p` to `topP` in the Bedrock Titan and AI21 completions adapters (#25795, @Yash-Chindam)
- [Tracing / UI] Fix token totals for grouped trace sessions (#25608, @adamgurary)
- [Tracing] Fix `strands.autolog` crash on foreign OpenTelemetry spans (#25807, @Hasnaathussain)
- [Models / Scoring] Bound apt socket timeouts in generated serving Dockerfiles (#25800, @copilot-swe-agent)
- [Tracing / UI] Fix custom trace views in the session trace drawer (#25779, @joshuawong-db)
- [Tracking] Fail fast in `mlflow server` when `MLFLOW_FLASK_SERVER_SECRET_KEY` is unset for `basic-auth` (#25754, @tanghaoji)
- [Gateway] Stop forwarding client auth headers on passthrough routes (#25129, @uuzzrm)
- [UI] Fix session-level scorer evaluation silently dropping selected sessions (#24937, @demonze)
- [Tracking] Preserve the original exception when cleanup fails in `remove_on_error` (#25626, @NestDream)
- [Tracing] Enable async trace logging by default for Claude Code (#25541, @mukeshbhandarkar)
- [Evaluation / Tracking] Authorize `scorer/invoke` and bind traces to the caller's experiment (GHSA-6c27-cp6h-c66m) (#25721, @kriscon-db)
- [Build] Fail the `mlflow-skinny`/`mlflow-tracing` build instead of shipping an empty wheel (#25713, @siddharthgaur1)
- [Evaluation] Fix `evaluate` list input normalization for NumPy targets (#25623, @CoralGarden52)
- [Tracking] Enforce password policy on the basic-auth password-update path (GHSA-v67f-7g57-fjhv) (#25722, @kriscon-db)
- [Gateway] Preserve an unset `max_attempts` in `FallbackConfig.from_proto` (#25532, @VenishPaneliya)
- [UI] Fix Assistant Bash execution on Windows selector loops (#25687, @joshuawong-db)
- [UI] Fix MLflow Assistant CLI providers on Windows with >1 server worker (#24418, @joshuawong-db)
- [Scoring] Reject unsupported `env_manager` values when building a model container (#25514, @alekseevpavel04)
- [Model Registry] Return None for unset deployment_job_state in UC model-version converters (#25690, @kriscon-db)
- [Model Registry] Fix `ModelVersion.to_proto` dropping `deployment_job_state` (#25635, @2sumtech)
- [Server-infra] Count fragment selections in GraphQL query-cost limits (#25665, @kriscon-db)
- [Server-infra / Tracking] Require model_id permission for LogMetric/LogBatch metric routing (#25664, @kriscon-db)
- [Tracing / Tracking] Avoid re-serializing unmodified LazySpan JSON on get-trace-artifact. (#24569, @shivamAmrutia)
- [Evaluation / Gateway] Apply Vertex Anthropic request fields in `adapter_class` so judges work (#25556, @Yash-Chindam)
- [Evaluation] Fix bullet stripping eating leading hyphens in failure labels (#25588, @copilot-swe-agent)
- [Evaluation / Tracking] Release Databricks SDK connections in `rest_utils.http_request` (#25561, @TimMsnBlueforte)
- [Tracing] Ignore cross-async-context `ValueError` when detaching a span (#22945, @SahilKumar75)
- [Tracing / UI] Add span link UI to redesigned trace explorer (#25573, @B-Step62)
- [Build / Scoring] Exclude `anyio` 4.15.0 which breaks server `/health` (#25559, @joshuawong-db)
- [Prompts / Tracking] Log Catalog Explorer URL in `register_prompt` (#24778, @adamgurary)

Documentation updates:

- [Docs / Tracing] Update bundled `mlflow/assistant/skills` to latest upstream (#26455, @B-Step62)
- [Docs] Add a Custom Trace Views page to the tracing docs (#26356, @rrioh)
- [Docs] Update Model Registry tutorial for skops serialization (#26287, @copilot-swe-agent)
- [Docs / Evaluation / Gateway] Document TypeSafe judges and System One Gateway usage (#26153, @joshuawong-db)
- [Docs / Tracing / UI] Use hosted MLflow setup wizard in docs and OSS onboarding (#25949, @B-Step62)
- [Docs] Document missing span types WORKFLOW, TASK, GUARDRAIL and EVALUATOR (#25736, @setsaa)
- [Docs / Model Registry / Prompts] Correct `register_prompt` return type documentation (#25650, @copilot-swe-agent)
- [Build] Nudge Copilot code review to verify when it's cheap (#25586, @copilot-swe-agent)

Small bug fixes and documentation updates:

#26464, #26458, @tanghaoji; #26457, #26456, #26419, #26404, #26403, #26401, #26398, #26391, #26389, #26386, #26385, #26384, #26383, #26382, #26381, #26380, #26379, #26372, #26371, #26357, #26354, #26353, #26350, #26349, #26347, #26345, #26343, #26344, #26330, #26329, #26326, #26325, #26324, #26323, #26322, #26318, #26304, #26299, #26296, #26295, #26294, #26286, #26285, #26281, #26280, #26264, #26255, #26196, #26195, #26183, #26169, #26167, #26168, #26155, #26139, #26145, #26135, #26132, #26118, #26113, #26112, #26110, #26107, #26106, #26098, #26094, #26065, #26044, #26038, #26035, #26030, #26028, #26023, #26020, #26018, #26014, #26013, #26010, #25998, #25996, #25995, #25981, #25968, #25947, #25943, #25939, #25932, #25930, #25910, #25907, #25904, #25902, #25901, #25900, #25896, #25893, #25894, #25876, #25875, #25871, #25866, #25864, #25850, #25846, #25836, #25828, #25819, #25815, #25816, #25814, #25813, #25812, #25811, #25810, #25809, #25804, #25801, #25787, #25786, #25782, #25770, #25765, #25763, #25759, #25758, #25757, #25753, #25752, #25738, #25737, #25731, #25729, #25726, #25724, #25725, #25723, #25705, #25691, #25689, #25688, #25678, #25677, #25674, #25673, #25671, #25669, #25668, #25667, #25661, #25658, #25657, #25656, #25655, #25654, #25652, #25651, #25645, #25642, #25633, #25631, #25628, #25625, #25624, #25620, #25622, #25621, #25619, #25617, #25616, #25614, #25611, #25605, #25603, #25602, #25596, #25594, #25595, #25591, #25592, #25590, #25567, @copilot-swe-agent; #26427, #26424, #26242, #26181, #25952, #25719, #25803, @B-Step62; #26429, @aaronteo-db; #26292, #26257, #26246, #25969, #26120, #26102, #26063, #25964, #25584, #25694, #25582, #25580, #25565, @joshuawong-db; #26263, #26068, #25936, @dependabot; #26245, #26244, @anishmehta24; #25979, @jonburdo; #26205, #25993, #25555, #25550, #25293, #25285, #26012, #25686, #25685, #25684, #25557, #25566, @kriscon-db; #25923, @cyficowley; #24761, @Zuhef; #25200, @bardenr; #24680, #25589, #24877, @NeriCarcasci; #23128, #22974, #24760, #24588, @kramaranya; #22568, #22520, @mprahl; #26124, @HumairAK; #26081, @daanknoope; #25569, @IgorShishkin12; #24699, @Andrej730; #25999, @M-Iswarya2; #25960, @TomeHirata; #25903, @harupy; #24999, @kaikaila; #25134, @MarkHe1222; #25717, @acheamponge; #25583, @hpenedones; #25539, @gustaff-weldon; #25644, @adamgurary; #25636, @chenlichao

## 3.16.0 (2026-09-03)

MLflow 3.16.0 includes several major features and improvements

Breaking changes:

- [Server-infra / Tracking] basic-auth: enable fail-closed authorization by default (#25308, @PattaraS)
- [Build / Models] Drop cross version testing for pyspark < 3.4.4 (#25098, @harupy)
- [Gateway / Tracing] fix: Serve FastAPI-native routers under `--static-prefix` (#24511, @SeiichiroYoshioka)

Features:

- [Evaluation / Tracing / Tracking] Add mlflow skills agent hints for GenAI anti-patterns (#25496, @james-fletcher-db)
- [Tracing] Add shell-based MLflow Tracing setup wizard (#25441, @B-Step62)
- [Gateway] Support per-user budget policies in the AI Gateway (USER scope + principal) (#24371, @joelrobin18)
- [Tracing / UI] Add trace-table column reordering to V4 traces tab (#25428, @joshuawong-db)
- [Tracing / UI] Add `Expectation` field to the traces table filter UI (#25460, @creater29)
- [Tracing / UI] Add saved views to MLflow demo (#25392, @joshuawong-db)
- [Tracing / UI] Add configurable custom trace columns (tags + metadata) to Traces V4 (#25427, @joshuawong-db)
- [Tracing / Tracking / UI] Refresh the Traces V4 table: row density, header, and navigation (#25354, @joshuawong-db)
- [Tracing / UI] Mount Traces V4 as the default traces experience (#25424, @joshuawong-db)
- [Tracing / UI] Port redesigned trace explorer (v2) to OSS (#25355, @joshuawong-db)
- [UI] Deprecate the experiment Sessions tab in favor of Traces session grouping (#25350, @joshuawong-db)
- [Evaluation / Tracing] feat(typescript): add `logFeedback` and typed trace assessments (#25169, @rajudandigam)
- [Tracing] Point coding agents at the MLflow tracing skill on `import mlflow` (#25247, @harupy)
- [Evaluation / Gateway] Support UC model services in built-in judges (#25246, @TomeHirata)
- [Tracing / UI] Enable `shouldEnableModelTraceExplorerCustomTraceView` in OSS (#25245, @aaronteo-db)
- [Tracking] jobs: add configurable Huey storage URL for Redis (#22653, @jeevan6996)
- [Tracking] [chart] Add optional External Secrets Operator support (#24523, @habibaikram1)
- [Evaluation] Enrich `mlflow scorers list --builtin` with the full scorer catalog (#25003, @joshuawong-db)
- [Tracing / UI] feat(ui): display scorer description in tooltip for custom judges (#22043, @adamgurary)
- [UI] Add Image Grid toggle for run parameters (#23705, @jdoughty04)
- [Tracing / Tracking / UI] [Custom View] Enforce saved view limit per experiment (#25064, @tanghaoji)
- [Tracking] [1/6] basic-auth: fail-closed authorization net + coverage guard (#25065, @PattaraS)
- [Build / Scoring] Bump model serving image to Ubuntu 24.04 and Python 3.11 (#25089, @harupy)
- [] Add SpanLink support to TypeScript SDK (#23480, @robinnarsinghranabhat)
- [Docs / Tracking] [Custom View] Increase experiment tag value limit to 20000 (#25062, @aaronteo-db)
- [Tracing / Tracking] feat(ts-sdk): add `MLFLOW_TRACKING_AUTH=kubernetes`/`kubernetes-namespaced` support (#24243, @robinnarsinghranabhat)
- [Tracing / UI] [Custom View] Add custom view deletion (#25057, @tanghaoji)
- [Tracing / UI] [Custom View] Support local Assistant providers with structured responses (#25034, @tanghaoji)
- [Tracing / UI] [Custom View] Submit custom view build prompts directly to Assistant (#25026, @aaronteo-db)
- [] Support optimizing chat-type prompts in `optimize_prompts` (#23488, @gaurav0107)
- [Docs / Tracking] Add `--artifact-policy retarget` to `mlflow db move-resources` for repointing experiment artifact roots (#24635, @gauthierpiarrette)
- [] [5 / N] Add custom view tab UI, save/rename, and experiment tag persistence (#24798, @aaronteo-db)
- [Evaluation] Expose `generate_rationale_first` through `make_judge` (#25002, @aaronteo-db)
- [Tracing / UI] [4/N] Add client-tool pause/resume for `render_custom_view` in Assistant (#24796, @aaronteo-db)
- [Tracing] Enable OpenCode tracing plugin to include reasoning/thinking content in the Span (#22997, @robinnarsinghranabhat)
- [UI] feat: enable parent-child run view in GenAI mode (#24790, @pasainatan)
- [Tracing] Add workspace support to Claude Code plugin (#23773, @Gkrumbach07)
- [Evaluation] Add Databricks scorer versioning support (#24940, @nihalmenon)
- [Tracking] Add artifact_path support for logged model artifacts (#23147, @Sanskar121543)
- [Tracing / UI] [3/N] Add custom view persistence model and prompt context builder (#24794, @aaronteo-db)
- [Tracing / UI] [2/N] Add data-source binding and A2UI message/template validator (#24792, @aaronteo-db)
- [Gateway] Add 13 new models to Databricks AI Gateway model catalog (#24893, @TomeHirata)
- [Evaluation / Tracking / UI] Add Assistant analyze action to evaluation runs (#24865, @joshuawong-db)
- [UI] [1/N] Updated A2UI catalog schema and added typed primitives for custom trace views (#24788, @aaronteo-db)

Bug fixes:

- [Tracing] Fix host-only Databricks CLI commands in tracing setup (#25529, @B-Step62)
- [Model Registry] [BUGFIX] Preserve empty webhook fields in partial `update_webhook` calls (#25509, @CoralGarden52)
- [UI] Wrap the traces toolbar so custom-date controls don't overflow off-screen (#25512, @joshuawong-db)
- [Tracing / UI] Fix V4 trace drawer review action (#25510, @joshuawong-db)
- [Tracing / UI] Fix Custom Views in Traces V4 (#25488, @joshuawong-db)
- [Evaluation / Tracking] Fix proto conversion of `DatasetRecordSourceType.UNSPECIFIED` dataset record sources (#25230, @2sumtech)
- [Tracing / UI] Fix Traces V4 "1 of 0" footer count on exact trace-id search (#25483, @joshuawong-db)
- [Tracing] fix: prevent async trace queue deadlock during flush (#25264, @mukeshbhandarkar)
- [Evaluation] Fix `IndexError` in `merge_records` after `to_dict`/`to_df` on empty `EvaluationDataset` (#25498, @TomeHirata)
- [Tracking] Fix integer/varchar type mismatch in WorkspaceAwareSqlAlchemyStore experiment_id filters (#25232, @mayuriphad)
- [Model Registry] [BUGFIX] Preserve status in partial `update_webhook` calls (#24842, @abligail)
- [Tracking] Fix `search_logged_models` quoted-value parsing and invalid-operator message (#25398, @VenishPaneliya)
- [Tracing] Keep `@mlflow/openai` Chat Completion spans open during streaming (#25416, @copilot-swe-agent)
- [Build] Fix the Helm chart ServiceMonitor rendering a null metrics path (#25365, @aqeelat)
- [Scoring] Return 400 instead of 500 for a non-UTF-8 scoring request body (#25173, @tushardev-365)
- [UI] Fix: show assistant floating button on remote servers with `MLFLOW_ENABLE_REMOTE_ASSISTANT=true` (#25394, @TomeHirata)
- [UI] Include `traceId` query param in trace navigation links (#25375, @NJAHNAVI2907)
- [Models] Fix pyfunc load crash on ONNX `(name, options)` provider entries (#25310, @rrioh)
- [Tracking] fix: use chunked I/O in HdfsArtifactRepository to prevent OOM (#21941, @OneSizeFitsQuorum)
- [Build / Tracking] Fix Windows CI failures: drive-letter paths and OS error messages (#25382, @TomeHirata)
- [Models] Fix empty Responses Agent output streams (#25388, @copilot-swe-agent)
- [Prompts] Remove redundant text from GEPA reflective datasets (#25387, @copilot-swe-agent)
- [Evaluation] Fix stale expectations and record counts on dataset export (#25265, @mprahl)
- [Docs] fix: correct max_output_tokens for 10 Databricks-hosted models (#25360, @TomeHirata)
- [Tracing / UI] Normalize span links from OTLP endpoints in the trace explorer (#25319, @khaledsulayman)
- [Tracing] Flush the `SpanBatcher` from the trace flush paths so UC-table spans are exported (#25260, @alekseevpavel04)
- [UI] Fix autoscale layout state in metric charts (#25314, @PrithviBadiga)
- [UI] Preserve chart section when switching chart type in `RunsChartsConfigureModal` (#25283, @DaoDaoNoCode)
- [Scoring / Tracking] Fix scorer experiment_id VARCHAR binds on PostgreSQL + psycopg v3 (#25315, @rexminnis)
- [Gateway] Fix streaming passthrough skipping fallback (#25268, @TomeHirata)
- [Evaluation] Propagate eval_retry_context flags into the scorer thread pool (#25318, @joshuawong-db)
- [] feat: add rate limiting and retry support to automatic evaluation path (#24702, @rahul-oss-sap)
- [UI] fix: Ensure consistent ordering of runs for charts (#25019, @pasainatan)
- [Tracing] Fix basic auth overriding Kubernetes auth in Python SDK (#25131, @karimitanii)
- [Tracking] Ignore S3 directory markers in artifact listing (#23250, @Vinno97)
- [Tracking] [8/8] basic-auth: gate native FastAPI job routes on per-job ownership (#25102, @PattaraS)
- [Gateway / Tracking] [7/8] basic-auth: fail-closed enforcement for native FastAPI routes (#25101, @PattaraS)
- [Evaluation / Tracking] [6/6] basic-auth: gate presigned/invoke/demo/metric-twin; empty the debt list (#25071, @PattaraS)
- [Gateway] basic-auth: redact gateway secrets-config passphrase signal from non-admins (#25298, @PattaraS)
- [UI] Fix stale deps and example in the Optimize Prompt modal (#25143, @PattaraS)
- [Gateway / Tracking] [5/6] basic-auth: gate gateway guardrail/budget/config/discovery + filter list endpoints (#25070, @PattaraS)
- [Tracing / Tracking] Fix $0.00 cost panel for bare Databricks serving-endpoint model names (#24620, @adamgurary)
- [Tracing / Tracking] Read top-level cache_read/creation token counts in `openai` autolog (#24618, @adamgurary)
- [UI] [MLflow Assistant] Fix trace drawer closing when opening the Assistant provider picker (#25255, @aaronteo-db)
- [] [Security] Deny Assistant Read tool file access when no project directory is configured (#24513, @LiteshGhute)
- [Tracking] Skip `entry_point.getLogger()` when unavailable in dynamic token config provider (#25207, @serena-ruan)
- [UI] Fix visibility control bug for Evaluation Runs in Gen AI mode (#25094, @pasainatan)
- [Tracking] [4/6] basic-auth: gate job routes on per-job ownership (#25069, @PattaraS)
- [Tracing / Tracking] Offload `log_spans()` from the async event loop (#25185, @HumairAK)
- [Evaluation / Tracing / Tracking] Fix late-binding closure in `configure_autologging_for_evaluation` configuring the wrong flavor (#25135, @Koustav-github)
- [Evaluation / Tracking] [3/6] basic-auth: gate issue routes on experiment permission (#25067, @PattaraS)
- [Models] Parse schema datetimes as nanoseconds under pandas 3 (#25119, @harupy)
- [Models] Bound pandas in logged requirements for prophet <1.2.2 (#25118, @harupy)
- [Evaluation / Tracking] [2/6] basic-auth: gate evaluation dataset routes on experiment permission (#25066, @PattaraS)
- [Tracking] [1/6] basic-auth: fail-closed authorization net + coverage guard (#25065, @PattaraS)
- [Tracing / UI] Add copy button for markdown-rendered span values in trace explorer (#24619, @adamgurary)
- [UI] Link evaluation datasets from the run overview dataset drawer (#25061, @PattaraS)
- [Tracing] Map OpenInference prompt-cache token counts in `OpenInferenceTranslator` (#25039, @felix-xsenda)
- [Tracking] Prevent object-store artifact deletion from removing sibling paths (#25024, @yangbaechu)
- [Docs / Tracing] Honor explicit set_outputs() inside the @mlflow.trace decorator (#24624, @adamgurary)
- [Tracking] [tracking] Fix system metrics resume step without metric history mate… (#23401, @iis-MarkKuang)
- [] fix(gateway): handle missing finish_reason in openai_compatible streaming (#24111, @lavkeshdwivedi)
- [Tracking] fix: Stop `SearchUtils._get_value` from silently dropping dataset IN clause values (#25045, @kaikaila)
- [Tracing] Surface trace-export auth failures at ERROR instead of silently dropping traces (#24847, @adamgurary)
- [Models] Fix PyFunc artifact path collisions (#24681, @yangbaechu)
- [Build] Bump Docker base image from `python:3.10-slim-bullseye` to `python:3.11-slim-trixie` (#24961, @mille-printemps)
- [Models] Fix remaining `torch_dtype` deprecation warnings on load and save paths (#25017, @rrioh)
- [Tracking] Bound `log_batch` duplicate-metric recovery in `SqlAlchemyStore` by batch size (#24683, @jayceguo)
- [] Fix `pydantic-ai-slim` version detection in autologging (#24959, @jiahao6635)
- [Gateway] fix(gateway): preserve provider usage extras (#25010, @uuzzrm)
- [Tracking] fix(langchain): elevate secondary autolog exception handlers to `logger.warning` (#22040, @adamgurary)
- [UI] fix(ui): Batch run fetching in `CompareRunPage` to avoid one request per run (#24894, @daniellok-db)
- [Tracing / Tracking] perf(tracing): index trace archival candidate ordering (#24976, @medisean)
- [Gateway] Preserve provider usage extras in OpenAI-compatible gateway (#25000, @uuzzrm)
- [Models] Fix Windows separators in pyfunc artifact paths (#24432, @evanwrm)
- [Tracking] Fix cross-batch deadlock in concurrent log_batch latest_metrics writes (#24941, @Michael97-li)
- [Tracking] Avoid re-enabling externally-disabled loggers in `_configure_mlflow_loggers` (#24957, @aaronteo-db)
- [Evaluation] Preserve schema maps when enforcing strict JSON schemas (#24193, @sairavuri-sudo)
- [Tracing] Fix flaky `test_search_traces_yields_expected_dataframe_contents` by flushing before snapshotting (#24996, @harupy)
- [Gateway] Handle zstd-compressed request bodies on the AI Gateway (#24784, @midhunsomu)
- [Tracing / Tracking] Surface Anthropic prompt-cache token counts in `mlflow.pydantic_ai.autolog` (#23052, @JasonPan)
- [Tracing] Resolve UC path from active experiment when using `get_trace` with a plain ID (#24700, @aishdbx)
- [Tracing] Validate trace exists in link_prompts_to_trace (fixes #24067) (#24303, @zibranxo)
- [UI] Hide redundant metric names in chart cards (#23212, @xianjianlf2)
- [Gateway] Fix Bedrock gateway grouping of parallel tool results (#24309, @shivamAmrutia)
- [Tracing / Tracking] fix: use response model name for openai chat (#22325, @hansen-young)
- [Gateway] Reject unspecified `linkage_type` in gateway model configs instead of returning 500 (#24664, @KunalBharadwaj)
- [Docs / Evaluation / Tracing] Fix: Add trace completion buffer to prevent online evaluator from skipping long-running traces (#22006, @amitmodi)
- [Models] Fix `torch_dtype` deprecation warning on transformers model load (#24929, @serena-ruan)
- [Tracing] Fix basic-auth after-request handler registration (#24322, @sun-andsky)
- [Gateway] Support Vertex AI `eu`/`us` multi-region endpoints in gateway provider (#24932, @aaronteo-db)
- [UI] Allow valid Kubernetes workspace names with consecutive hyphens (#24229, @divya0709)
- [Models / Tracking] Fix model-metric-dataset association broken by stale cached `ActiveRun` outputs (#21855, @daniellok-db)
- [Tracing] Capture Bedrock prompt caching token fields and normalize input tokens to include them (#24899, @gauthierpiarrette)
- [Tracking] Pre-import `databricks.sdk` in Databricks to avoid telemetry deadlock (#24841, @aaronteo-db)
- [Tracing] Support haystack 3.x in haystack autologging (#24744, @harupy)
- [Tracing] Honor UC-backed trace storage in Databricks model serving (#24806, @james-fletcher-db)
- [Tracking] Do not hard-fail `is_flavor_supported_for_associated_package_versions` when flavor module is not installed (#24846, @adamgurary)
- [UI] fix(ui): Fix Chart view unresponsiveness via virtualization in `RunsChartsDraggableCardsGridSection` (#24012) (#24424, @Alwaysgaurav1)
- [] Fix `claude_code` provider exceeding Windows `cmd.exe` command-line limit (#24440, @joshuawong-db)
- [UI] Fix RestoreRunModal to show actual error instead of hardcoded message (#24731, @mihir2921)
- [UI] Fix DeleteRunModal to show actual error instead of hardcoded message (#24730, @mihir2921)
- [UI] [UI] Show error notification when permission-denied for USER role actions (#24722, @mihir2921)
- [Build / Models] Add support for pandas 3.x (#23719, @twanahc)
- [Model Registry] Fix model version string to int cast in registry stores (#24565, @qubeena07)

Documentation updates:

- [Docs] Fix environment variable expansion in `docker/README.md` (#25474, @CoralGarden52)
- [Build] Use `Chart.appVersion` for the Helm example image (#25458, @CoralGarden52)
- [Docs / Tracing] docs: add TypeScript examples to Kubernetes auth page (#25083, @robinnarsinghranabhat)
- [Docs] Clarify trace-data scope in `detect-issues.mdx` (#25386, @copilot-swe-agent)
- [Docs] Add Red Hat OpenShift AI to hosting options (#25151, @B-Step62)
- [Docs / Tracing] Honor explicit set_outputs() inside the @mlflow.trace decorator (#24624, @adamgurary)
- [Docs / Tracing] docs: clarify Databricks profile, LangGraph autolog, runs-vs-traces, span attributes (#24954, @adamgurary)
- [Docs / Tracing] docs: warn that delete_traces() does not support Databricks Unity Catalog traces (#24647, @adamgurary)
- [Docs / Gateway] Clarify LiteLLM is an optional extension in AI Gateway docs (#24787, @TomeHirata)

Small bug fixes and documentation updates:

#25558, #25553, #25392, #25421, #25407, #24828, #25295, #25249, #25055, #24827, @joshuawong-db; #25547, #25127, #24884, #25501, #24714, #24913, #24879, @B-Step62; #25544, #25542, #25540, #25538, #25537, #25534, #25531, #25530, #25506, #25466, #25436, #25408, #25405, #25390, #25320, #25256, #25023, #25014, #24993, #24992, #24988, #24986, #24955, #24872, #24855, #24856, @copilot-swe-agent; #25545, #25502, #25486, #25485, #25482, #25481, #25478, #25475, #25468, #25467, #25464, #25462, #25461, #25465, #25457, #25456, #25452, #25450, #25447, #25446, #25443, #25437, #25430, #25432, #25423, #25429, #25409, #25420, #25417, #25419, #25401, #25404, #25402, #25396, #25393, #25368, #25358, #25346, #25344, #25343, #25342, #25341, #25339, #25338, #25337, #25335, #25334, #25325, #25316, #25312, #25277, #25276, #25252, #25165, #25163, #25162, #25161, #25160, #25159, #25158, #25156, #25154, #25153, #25152, #25144, #25142, #25124, #25122, #25117, #25109, #25110, #25106, #25103, #25100, #25099, #25096, #25090, #25092, #25091, #25088, #25048, #25047, #25042, #25041, #25037, #25030, #25032, #25031, #25029, #25022, #24996, #24991, #24990, #24987, #24982, #24980, #24977, #24978, #24975, #24974, #24973, #24972, #24971, #24970, #24968, #24966, #24965, #24910, #24908, #24922, #24911, #24909, #24901, #24866, #24874, #24853, #24840, #24839, #24834, #24791, #24751, #24770, @harupy; #25533, #25528, #25305, #25304, #25302, #25296, #25222, @kriscon-db; #25412, #25309, @IgorShishkin12; #25520, #25519, #25015, #24945, #24943, #24944, #24902, #24904, #24905, #24903, @dependabot; #25081, #24880, #24802, @mprahl; #25505, #25500, #25480, #25379, #25360, #25351, #24754, @TomeHirata; #25477, #25459, @CoralGarden52; #25180, @miyakido; #25369, @d0w; #25400, @ArrayPD; #25391, #25329, #25104, @tanghaoji; #25374, @brandonhawi; #24276, #24222, @khaledsulayman; #25272, @kaikaila; #25300, #25097, #25046, #24838, @PattaraS; #24998, @juliafmorgado; #25251, #25212, #25211, #25186, #25060, #25059, #25028, #25025, @aaronteo-db; #25202, @aravgarg28; #22653, @jeevan6996; #25164, @jaceklaskowski; #24925, @darkdi; #25040, @rrioh; #24914, @smoorjani; #24892, @codechrl; #24927, @serena-ruan; #24323, #24678, @NeriCarcasci; #24516, @gauthierpiarrette; #24732, @mihir2921; #24779, @daniellok-db

## 3.15.2 (2026-08-25)

MLflow 3.15.2 is a patch release that includes several major features and improvements.

Features:

- [Evaluation] Support immutable evaluation dataset versions (#24845, @danielseong1)
- [Evaluation] Add scorer_ensemble primitive for combining scorer results (#24749, @alkispoly-db)

Bug fixes:

- [Evaluation] Preserve base judge invocation flow in MemAlign aligned judges (#24883, @veronicalyu320)
- [Tracking] Pre-import `databricks.sdk` in Databricks to avoid telemetry deadlock (#24841, @aaronteo-db)
- [Build / Tracking] Align `runs.status` constraint metadata (#24890, @joshuawong-db)

## 3.15.1 (2026-08-03)

MLflow 3.15.1 is a patch release that includes bug fixes and documentation updates.

Bug fixes:

- [Model Registry] Skip `env_pack` on ARM client images (#24762) (#24835, @qyc)
- [Scoring / Tracking] Harden version parsing against missing/non-PEP440 versions on Databricks Serverless (+ lint rule) (#24799) (#24813, @PattaraS)

Documentation updates:

- [Docs] Clarify scorer versioning documentation (#24769) (#24805, @nihalmenon)

## 3.15.0 (2026-07-31)

MLflow 3.15.0 includes several major features and improvements

### Major New Features

- **🧩 [MCP Registry](https://mlflow.org/docs/latest/genai/mcp-registry/)**: A centralized catalog for registering, versioning, and sharing Model Context Protocol servers — with semantic-versioned configs, promotable aliases, tags, auto-discovered tools, and ready-made connection instructions for Claude Code and `.mcp.json`. Manage it from the UI, REST API, or Python!
- **🤖 MLflow Assistant enhancements**: The in-app AI assistant now supports multiple LLM providers (Claude Code, Codex, and OpenAI-compatible/Gateway endpoints) chosen from a single settings page, displays live per-session token usage and estimated cost in the composer, and is easier to set up — `mlflow agent setup` can enable it in one prompt, with API keys stored securely in the Gateway's LLM Connections.
- **🗂️ Sharable table views**: Save named views of the Runs table — capturing columns, order, widths, filters, and sort — and share them by URL.
- **⚡ Proxy-less artifact upload/download via presigned URLs**: Large artifact transfers can now bypass the tracking server and talk directly to cloud storage (e.g. S3) through presigned URLs, cutting server load and timeouts on big files. We fall back to proxied transfer automatically for backward compatibility.
- **🖼️ Multi-modal attachments in LLM judges**: `{{ trace }}` judges created with `make_judge()` can now _see_ images captured in trace spans via a new `get_span_image` tool, which fetches attachments as base64 data URLs and passes them to multimodal models (Anthropic, Gemini, and OpenAI-compatible via litellm) — enabling evaluation of vision tasks, screenshots, and other visual content.

### Other Assorted Features & Improvements:

- [Tracing / Tracking] Add Pydantic AI 2.x autologging support (#24721, @B-Step62)
- [Tracing / UI] [3/3] Add action recommendation for low-value issue detection result (#24580, @B-Step62)
- [Gateway] Support per-endpoint budget policies in the AI Gateway (#24370, @joelrobin18)
- [Evaluation / Gateway] Add `sap-ai-core:/` provider for SAP AI Core Orchestration v2 with `extra_headers` support (#24356, @shivamxtech)
- [Model Registry] [Model Registry] Migrate UC model artifact download to native temp-creds (#24576, @AknA13)
- [Gateway / Tracing / UI] [2/3] Simplify issue detection start modal (#24579, @B-Step62)
- [Tracing / UI] [1/3] Run issue detection in the background (#24578, @B-Step62)
- [Tracing] [BUG] Fix otel parent context propagation (#24444, @iyashk)
- [Model Registry] [Model Registry] Gate UC model-registry client on native `/api/2.1` endpoints (#24517, @AknA13)
- [Docs / Tracking] Enable artifacts-only mode with workspaces (#24452, @kramaranya)
- [Tracing / UI] Stop eagerly prefetching full neighboring traces in tracing UI (#24411, @DaoDaoNoCode)
- [Docs / Gateway] Authenticate OpenAI-protocol coding agents through the RBAC gateway (#24294, @joshuawong-db)
- [Tracing] feat: add search traces to typescript sdk (#23660, @WUMIKE233)
- [Prompts / UI] Add per-tool cards with a Monaco JSON editor and Format action to the Playground (#24129, @tanghaoji)
- [Prompts / UI] Redesign Playground `Tools` settings with an Add-tools entry flow (#24102, @tanghaoji)
- [] feat: add Cursor model catalog with Auto and Composer 2.5 pricing (#24078, @TomeHirata)
- [Tracing / Tracking] Support numeric assessment trace filters (#23948, @tanghaoji)

Bug fixes:

- [Tracing] Compute `mlflow.llm.cost` for Claude Code plugin traces on Databricks (#24416, @harupy)
- [UI] Fix artifact direct download capability checks in UI (#24748, @B-Step62)
- [Tracing / UI] Refresh traces saved-view on load across multiple windows (#24746, @joshuawong-db)
- [UI] Fix UnauthorizedError constructor message (#24729, @mihir2921)
- [UI] Fall back to nested spans for Chat Sessions turn content (#24703, @MannXo)
- [Tracing / Tracking] Fix experiment GC cascades for traces and logged models (#24351, @copilot-swe-agent)
- [Tracking] Fix workspace-enabled tracking store crash-loop when the default experiment is renamed (#24598, @daniellok-db)
- [Tracking] Fix Kubernetes auth token extraction for `kubernetes-client` 36+ (#24687, @HumairAK)
- [UI] Refresh Assistant config when leaving settings so the provider indicator isn't stale (#24704, @joshuawong-db)
- [Build] Fix `imagePullSecrets` for garbage collection CronJob (#24626, @nightcityblade)
- [UI] Lift Assistant floating button above bottom-pinned action bars (#24606, @joshuawong-db)
- [Evaluation / Tracing] Fix issue detection structured output schema (#24674, @B-Step62)
- [Models] Add `MLFLOW_ALLOW_PICKLE_DESERIALIZATION` guard to `mlflow.statsmodels` flavor (#24686, @B-Step62)
- [Tracking] Preserve static prefixes in notebook trace renderer URL (#24682, @mprahl)
- [UI] Fix blank and fields in run detail sidebar (#24634, @aishdbx)
- [Models / Scoring] Normalize reasoning content parts for `ChatAgentMessage` in `parse_message` (#24642, @iyashk)
- [UI] Fix Evaluation Runs `Actions` dropdown remaining clickable when no runs are selected (#24676, @daniellok-db)
- [UI] Surface truncated assistant streams as errors instead of a silent `done` (#24603, @joshuawong-db)
- [Tracking] Honor experiment grants on `--artifacts-only` servers when workspaces disabled (#24585, @PattaraS)
- [Tracking / UI] Bound get-history-bulk-interval memory by sampling metric history by row (#24305, @Mytolo)
- [Tracking] [BUG] Enforce artifact authorization on presigned download route in basic-auth (#24571, @iyashk)
- [Evaluation] Preserve explicit expectations in `mlflow.genai.evaluate` (#24561, @yangbaechu)
- [Gateway / UI] Support Portkey routing configuration in the AI Gateway (#24398, @rs-03)
- [UI] Show input modal submission errors inline instead of a transient toast in `GenericInputModal` (#23918, @Vedant-Agarwal)
- [Evaluation / Tracking] Enforce experiment permission on online scoring config endpoints (#24562, @aaronteo-db)
- [Tracing / Tracking] Propagate contextvars into trace read thread pool workers (#24456, @iyashk)
- [] Fix Windows path handling in artifact downloads (#20225, @acepace)
- [UI] Fix sidebar navigation and workflow type not updating on URL navigation or browser Back/Forward (#22116, @DaoDaoNoCode)
- [Gateway] Don't send `stream_options` from the Assistant to the gateway (#24552, @joshuawong-db)
- [Evaluation] Fix MemAlign guideline distillation against Databricks structured-output models (#24547, @veronicalyu320)
- [UI] fix: sort tags alphabetically in runs tag multiselect dropdown (#24134, @mysticalayushi)
- [Tracing] Fix LLM cost on autologged `ChatDatabricks` traces by preferring `ls_provider` (#24185, @james-fletcher-db)
- [Tracking] Fix pytorch `pt2` export for batch-size-1 `input_example` (use `Dim.AUTO`) (#24494, @B-Step62)
- [Tracing / Tracking] Fix double-counted trace token usage for rollup parent spans in `SqlAlchemyStore.log_spans` (#24339, @gauthierpiarrette)
- [Tracking] Fix `MlflowSparkStudy` pruner and direction handling (#24425, @hellocybernetics)
- [Gateway / Tracing / UI] Fix gateway Try-in-Browser traces rendering as raw `kvlist` data in the UI (#24400, @joelrobin18)
- [UI] Fix role modal resource pickers failing with `FEATURE_DISABLED` when workspaces are disabled (#24441, @joelrobin18)
- [Model Registry] [Model Registry] Restore oneof on TemporaryCredentials.credentials (#24489, @AknA13)
- [UI] [fix] Fix runs-table column reordering before pinned anchors (#24465, @joshuawong-db)
- [UI] Fix admin permission grants failing with `FEATURE_DISABLED` when workspaces are disabled (#24383, @joelrobin18)
- [UI] Fix `Columns` dropdown anchoring on the runs table (#24419, @joshuawong-db)
- [UI] Fix artifact viewer crash on text files with many lines (#23899, @jayceguo)
- [Tracing] Fix async trace export dropping workspace context (#24093) (#24275, @vatsalyd)
- [Tracing] fix: store OpenAI agent Generation span attributes under correct SpanAttributeKey constants (#24290, @RudraDudhat2509)
- [Tracing / Tracking] Fix Postgres deadlock between `start_trace()` and `log_spans()` on trace metadata (#24338, @joshuawong-db)
- [Tracing / Tracking] Avoid eager span deserialization for TRACKING_STORE trace reads. (#24331, @shivamAmrutia)
- [Gateway] Resolve workspace context before running FastAPI auth validators (#24368, @joelrobin18)
- [Tracing] Fix `RecursionError` corrupting deeply nested traces (#24362, @joshuawong-db)
- [Evaluation / Tracing] Fix `genai.evaluate` crash when a cloned trace is unavailable (#24357, @joshuawong-db)
- [Scoring] Handle uncut `{major}.x` minor in `DatabricksRuntimeVersion.parse` (#24353, @PattaraS)
- [Evaluation / Tracing] Fix basic-auth before-request validators invoking view functions (#24354, @joshuawong-db)
- [UI] Fix promo modal focus (aria-hidden) and show it on the empty models page (#24278, @aminehd)
- [Scoring] Fix `spark_udf` `InvalidVersion` on Databricks Serverless for `{major}.x` runtime image strings (#24336, @PattaraS)
- [Tracing] Fix trace OTLP encoding for lone surrogates (#24318, @sanatb187)
- [Model Registry / Models] Forward tags to registered ModelVersion in Model.log() (#24271, @Ankita7033)
- [Tracing / UI] Fix duplicate full-trace fetch for `TRACKING_STORE` traces in the trace UI (#24319, @PattaraS)
- [Models / Scoring] Honor declared ONNX execution providers at load time (#24232, @qyc)
- [Evaluation] Fix pos_label not propagated to evaluate ROC/PR/calibration curves (#24049, @immu4989)
- [Tracking] Resolve experiment id from workspace-prefixed artifact paths in auth proxy (#24214, @rakshithbk-moeng)
- [] Fix `DatabricksSDKModelsArtifactRepository` auth on serverless executors (#24247, @harupy)
- [Evaluation] Send strict-compatible `response_format` for AI Gateway judges and scorers (#24048, @B-Step62)
- [Model Registry] Require read permission on the source run or model when creating a model version (#24293, @PattaraS)
- [] Fix Vertex AI Gemini multi-turn tool calling (#24266, @joshuawong-db)
- [Tracking] Enforce update-run authorization on the LogInputs endpoint (#24291, @PattaraS)
- [Tracking] Honor `MLFLOW_S3_IGNORE_TLS` in multipart artifact upload (#24113, @yashmahamulkar)
- [Gateway / Tracking] Reject non-HTTP scopes in WSGI mount to fix WebSocket crash (#24274, @joshuawong-db)
- [Model Registry / Tracing / Tracking] Fix tracing provider thread leak and `set_experiment` silently re-enabling tracing (#24267, @PattaraS)
- [Tracing] Fix @mlflow/opencode dropping session metadata against published core (#24252, @joshuawong-db)
- [UI] [BUG] Fix #24170: surface direct (per-resource) permissions in Admin UI (#24253, @nghessss)
- [Model Registry] Fix DNS-rebinding SSRF bypass in webhook delivery (#24258, @PattaraS)
- [Tracing / Tracking] Fix Summary ignoring valid=False Assessments (#24251, @joshuawong-db)
- [Evaluation] Route DSPy judge optimizer Databricks models to Mosaic AI Gateway for Unity Catalog names (#24177, @veronicalyu320)
- [UI] Allow granting of tool call permissions on MLflow assistant (#24084, @joshuawong-db)
- [Build] Fix Python 3.14 compatibility in skill_installer by using pathlib.Path (#24103, @krishtyagi0109-pixel)
- [UI] Render playground tool-call args and JSON responses as code blocks (#24086, @tanghaoji)
- [] Support Gemini thought signature in AI Gateway (#24051, @vatsalyd)
- [UI] fix(playground): render tool_calls so prompts run with tools no longer show empty result (#24073, @tanghaoji)

Documentation updates:

- [Docs] Add documentation for MCP Registry feature (#24713, @dkuc)
- [Docs / Tracing] docs: troubleshoot $0 trace cost for unknown model names (#24705, @daniellok-db)
- [] docs: credential-expiry trace-drop cause in tracing FAQ, experiment_id in quickstart (#24692, @adamgurary)
- [Docs] Add Swagger UI API docs for MCP Server Registry (#24519, @dkuc)
- [Docs] docs: update auth REST API docs to reflect new RBAC endpoints (#23965, @Farzah11)
- [Docs] docs: fix broken auth REST API links causing Access Denied (#24280) (#24350, @Farzah11)
- [] Add Artifact Hub repository metadata and OCI install docs for the Helm chart (#24313, @B-Step62)
- [Docs] docs: update Omnigent integration page for pure OTel setup (#24240, @TomeHirata)
- [Docs] docs: add Omnigent tracing integration page (#24072, @TomeHirata)

Small bug fixes and documentation updates:

#24746, #24747, #24671, #24637, #24655, #24459, #24510, #24629, #24426, #24554, #24555, #24556, #24359, #24460, #24445, #23676, #24446, #24268, #24417, #24358, #24288, #24250, #24206, #24165, #23939, #23936, #23881, @joshuawong-db; #24743, #24723, #24720, #24694, #24695, #24706, #24698, #24693, #24636, #24675, #24673, #24672, #24663, #24632, #24630, #24628, #24627, #24625, #24548, #24216, #24208, #24205, #24158, #24159, #24136, #24095, #24119, #24106, #24104, #24085, @harupy; #24736, @henishborad; #24717, #24583, #24582, #24584, #24685, #24621, #24604, #24521, #24482, #24495, #24484, #24480, #24481, #24490, #24374, #24317, #24299, @B-Step62; #24656, @rrioh; #24696, #24600, #24601, @daniellok-db; #24657, @DaoDaoNoCode; #24217, @nananosirova; #24645, #24377, #24492, #24380, #21417, #24346, #24297, #24108, @mprahl; #24477, @dkuc; #24572, #24520, #24479, @jonburdo; #24505, @PattaraS; #24242, @Killian-fal; #24558, #24540, #24090, #24139, #24089, #24061, #24032, #24030, @aaronteo-db; #24176, @zcin; #24412, @AknA13; #24437, @smoorjani; #24361, @sun-andsky; #23873, @WeichenXu123; #24240, #24203, #24178, @TomeHirata; #24225, #24204, #24166, #24054, @tanghaoji; #23794, #24171, @kramaranya; #23251, @aakankshaduggal; #24151, #24150, @xq-yin; #24075, @kevin-lyn

## 3.14.0 (2026-06-17)

MLflow 3.14.0 includes several major features and improvements

### Major New Features

- **🚀 [One-command agent onboarding with `mlflow agent setup`](https://mlflow.org/docs/latest/genai/tracing/quickstart/)**: Install MLflow, set up tracing, and hand your favorite coding agent (Claude Code, OpenAI Codex, or OpenCode) the MLflow skills to instrument your app, all from a single command.
- **⚡ [Durable, low-latency tracing for Claude Code](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/claude_code)**: Roll out Claude Code tracing across a team with confidence: a write-ahead-log keeps it from slowing the agent, overwhelming the tracking server, or losing traces on a network blip or crash.
- **📝 [Review Queues for traces](https://mlflow.org/docs/latest/genai/assessments/review-queues)**: Assign traces to reviewers (or agents) and collect structured feedback and ground-truth annotations in the UI, written straight back onto the trace so they are immediately usable for evaluation.
- **🗂️ [Revamped evaluation dataset UI](https://mlflow.org/docs/latest/genai/datasets/)**: Browse, inspect, edit, and bulk-manage evaluation dataset records directly in the UI, with click-through to the source trace.
- **🧪 [Pytest integration for regression testing](https://mlflow.org/docs/latest/genai/eval-monitor/regression-testing)**: Write GenAI regression tests as plain pytest functions with the `@mlflow.test` marker, gate them in CI, and review test history and per-assertion judge results in the UI.
- **🎛️ [LLM Playground](https://mlflow.org/docs/latest/genai/prompt-registry/playground)**: Iterate on prompts in the browser against your AI Gateway endpoints and Prompt Registry versions, with settings, tools, structured output, and template variables.

### Breaking Changes

- [Models] Change `mlflow.sklearn` `serialization_format` default from `cloudpickle` to `skops` (#23987, @copilot-swe-agent)
- [Models] Change `serialization_format` default to `"pt2"` for `mlflow.pytorch.log_model` and `mlflow.pytorch.save_model` (#23988, @copilot-swe-agent)
- [Models] Change `serialization_format` default to `"skops"` in `mlflow.lightgbm` `log_model`/`save_model` (#23986, @copilot-swe-agent)

### Other Assorted Features & Improvements:

- [Evaluation / UI] [3/3] Show regression-test results in the existing eval-run UI (#23985, @B-Step62)
- [Prompts / UI] Add "Save prompt to registry" action to the Prompt Playground (#24021, @B-Step62)
- [Prompts] Prompt Playground (#23273, @TomeHirata)
- [Evaluation] [2/3] Add `EvaluationResult.passed`/`.reason` for `@mlflow.test` assertions (#23869, @B-Step62)
- [UI] Review queues: list the affected queues in the delete-question confirmation (#24002, @kriscon-db)
- [UI] Add shareable review queue URLs with a `startReview` deep link (#23941, @harupy)
- [UI] Allow editing a completed review in place in focus mode (#23967, @kriscon-db)
- [Tracing] Add `x-mlflow-run-id` support to OTLP trace ingestion (#23664, @sanatb187)
- [Evaluation / Tracing] [1/3] Add @mlflow.test pytest marker and assertion framework (#23864, @B-Step62)
- [UI] Improve review queue empty states with onboarding content (#23903, @B-Step62)
- [UI] Add `mlflow skills view/list` CLI (#23907, @joshuawong-db)
- [UI] Improve review queue list: flat layout, sortable columns, status filter (#23902, @B-Step62)
- [Tracing] Add `MLFLOW_WORKSPACE` support to OSS auth provider (#23927, @Nehanth)
- [Gateway] Add cached token pricing to Databricks model catalog (#23901, @TomeHirata)
- [Evaluation] Add `MLFLOW_GENAI_JUDGE_DEFAULT_MODEL` environment variable (#23860, @B-Step62)
- [Evaluation] Wire "Run judge(s)" submission in "Run Eval" in Evaluations Run page to POST /mlflow/genai/evaluate/invoke (#23781, @aaronteo-db)
- [Evaluation] Add rule-based built-in scorers: `RegexMatch`, `PIIDetection`, `ResponseLength` (#22571, @debu-sinha)
- [Tracing] Support Databricks backend in `mlflow agent setup` (#23783, @harupy)
- [Evaluation] Add POST /mlflow/genai/evaluate/invoke handler & job for UI-triggered eval runs (#23779, @aaronteo-db)
- [Tracing] [Claude Code] Support UC trace location via `MLFLOW_TRACE_LOCATION` (#23770, @B-Step62)
- [Tracing] [Codex] Support UC trace location via `MLFLOW_TRACE_LOCATION` (#23771, @B-Step62)
- [Evaluation / Tracking] [3/N] Label schemas: handlers + SDK + REST client (#23603, @kriscon-db)
- [Tracing / Tracking] Add `run_id` support for trace APIs (#23629, @sanatb187)
- [Evaluation / UI] Dataset v2 port (#23560, @B-Step62)
- [Evaluation / Tracking] Add OSS-native label schema entity, validation, and SQL store (#23597, @kriscon-db)
- [Tracing] Support mapping gen_ai.conversation.id to MLflow trace session (#23584, @SahilKumar75)
- [Tracing / UI] Added polling logic to live check and auto-refresh traces tab empty state with trace first ingestion (#23184, @vivian-xie-db)
- [Tracing] Add MlflowWalSpanExporter to hand traces off to the WAL daemon (#23641, @aaronteo-db)
- [Tracing] Support native UC trace ingestion from TypeScript SDK (#23562, @B-Step62)
- [Evaluation] Add Google ADK LLM judge scorers (`Hallucination`, `Safety`, `ResponseEvaluation`) (#22496, @debu-sinha)
- [Gateway] Add OpenAI `/responses/compact` passthrough route to AI Gateway (#23353, @id-jazzx)
- [Gateway] Add 21 new models to Databricks model catalog (#23520, @TomeHirata)

Bug fixes:

- [Evaluation] Fix `ChrfScore` RAGAS scorer instantiation due to class name mismatch (#24047, @B-Step62)
- [Tracing / Tracking] Map OpenAI Agents SDK guardrail spans to `SpanType.GUARDRAIL` (#24044, @B-Step62)
- [UI] Surface review-question modal failures as toasts (#24035, @kriscon-db)
- [Tracking] Prevent review queues from shadowing usernames (#24034, @kriscon-db)
- [Tracking] Make review-queue names unique case-insensitively (defined at table creation) (#24015, @kriscon-db)
- [Tracking / UI] Normalize review-queue add-items ids before the trace-existence check (#24029, @kriscon-db)
- [UI] Scope review-queue permission UX gate to the active workspace (#24031, @kriscon-db)
- [UI] Surface review-queue trace-removal failures and keep the selection on error (#24027, @kriscon-db)
- [UI] Surface assignable-users load error in review-queue pickers (#24020, @kriscon-db)
- [UI] Prefill review answers from the most recent assessment by timestamp (#24026, @kriscon-db)
- [UI] Surface review-queue self-assign failures with an error toast (#24018, @harupy)
- [Evaluation / Tracing] Fix genai.evaluate() dropping dataset expectations and tags with scorers=[] (#23957, @Incheonkirin)
- [UI] Require at least one question when saving review queue settings (#24007, @harupy)
- [UI] Send review-queue schema_ids only when the questions actually change (#24017, @kriscon-db)
- [UI] Block saving a review when a previously-answered question is cleared (#24008, @kriscon-db)
- [UI] Compare review-queue picker usernames case-insensitively (#24014, @kriscon-db)
- [Tracking] Bind review-queue completed_by to the authenticated caller (#24006, @kriscon-db)
- [UI] Fix non-functional JSON/Table toggle in the review queue full-trace explorer (#24005, @kriscon-db)
- [UI] Surface review-queue deletion failures instead of swallowing them (#24004, @harupy)
- [Tracing] Fix TS SDK traces storage when MLflow server uses a local FS artifact root without mlflow-artifacts:// uri schema (#23992, @aaronteo-db)
- [UI] Show minute fidelity in the review-queue "Date added" column (#23993, @kriscon-db)
- [UI] Review queues: show the optional rationale box in the question preview (#23995, @kriscon-db)
- [Tracing] Set model provider in Anthropic autolog so LLM cost is computed (#23972, @B-Step62)
- [Evaluation] Add missing `ContextUtilization` RAGAS scorer class (#23956, @B-Step62)
- [UI] Refresh per-trace queue membership after adding/removing review-queue items (#23940, @kriscon-db)
- [Gateway] Fix JSON response format for Gemini and Anthropic gateway providers (#23932, @tanghaoji)
- [Tracking] Fix `metrics/get-history` returning empty results when `max_results` is omitted (#23917, @Vedant-Agarwal)
- [UI] Auto-select default user queue on Review tab load (#23904, @B-Step62)
- [UI] Require at least one answer before completing a focused review (#23923, @kriscon-db)
- [Tracing / Tracking] Clean up review-queue items and assessment errors when a trace is deleted (#23913, @harupy)
- [Evaluation / Tracing] Support common RETRIEVER chunk content fields (#23867, @sanatb187)
- [Tracing / Tracking] Preserve OTel resource attributes during OTLP trace ingestion (#23829, @TomeHirata)
- [Gateway] Fix AI Gateway SSE large-frame read limit (#23880, @yashjiv15-jazzx)
- [Evaluation] Honor `OPENAI_BASE_URL` env var in OpenAI provider config (#23862, @B-Step62)
- [Build] @mlflow/XXXX package root points to missing dist/index.js (#23874, @WeichenXu123)
- [Build] Add auth extra for full docker image (#23892, @WeichenXu123)
- [Artifacts] Return 404 for missing Azure blob artifacts (#23832, @feynmanliang)
- [Tracking] Fix `_stop_listen_for_spark_activity` hanging indefinitely on CLOSE_WAIT socket (#23839, @kishor-rkrishnan)
- [UI] Install Codex/OpenCode skills at `.agents/skills` (#23847, @harupy)
- [Tracing / Tracking] Fix `mlflow.openai.autolog` span type resolution for `ChatCompletions` subclasses (#23759, @harupy)
- [Tracking] Fix `mlflow db upgrade` on a fresh database (#23752, @harupy)
- [Tracking] Expose workspace on experiment response (#23593, @joshuawong-db)
- [UI] Handle missing clipboard API in insecure HTTP contexts (#23598) (#23601, @srinjoy356)
- [Build / UI] Fix PDF artifact viewer `import.meta` SyntaxError (#23731, @harupy)
- [Tracking] Fix `_parse_extra_conf` for HDFS config values containing `=` (#23730, @copilot-swe-agent)
- [Prompts / UI] Hide experiment kebab on prompt details page (#23661, @harupy)
- [Tracking] Enforce upload artifact size for chunked requests (#23712, @dfgvaetyj3456356-hash)
- [Projects] Reject path traversal in project zip extraction (#23713, @dfgvaetyj3456356-hash)
- [Tracking] Prefer routed ASGI paths in FastAPI auth checks. (#23685, @HumairAK)
- [Tracing / Tracking] Restore `mlflow.crewai` autolog on crewai 1.14.5 (#23682, @harupy)
- [Tracing] Unwrap JSON-encoded `session.id` / `user.id` span attributes on ingest (#23642, @SahilKumar75)
- [Evaluation / Tracing / UI] Forward OpenAI custom base URL in Detect Issues flow (#23650, @harupy)
- [Tracking] Add ON DELETE CASCADE relationship for `SqlTraceInfo` to `SqlExperiment` (#23194, @Mytolo)
- [Tracing] Extend `mlflow.sourceRun` metrics filter to cover post-hoc linked OTLP traces (#23591, @RudraDudhat2509)
- [Tracing] UI does not show Judge costs (#23586, @WeichenXu123)
- [Tracking] [Security] Register auth validator for /ajax-api/3.0/mlflow/get-trace-artifact (#23317, @B-Step62)
- [Tracing] Fix pydantic-ai >= 1.78.0 ToolManager module rename (#23508) (#23528, @kishor-rkrishnan)
- [UI] Add `.jsonl` artifact previews (#23532, @bvolpato)
- [Tracking] Disable credentialed CORS when wildcard origins are configured (#23178, @B-Step62)
- [Evaluation] Fix judge fallback on event-based traces grading itself (#23445, @james-fletcher-db)

Documentation updates:

- [Docs / Evaluation] Add docs page for `@mlflow.test` pytest regression testing (#24011, @B-Step62)
- [Docs] Fix `make_judge` doc: self-referential deprecation note and link typo (#24046, @B-Step62)
- [Docs] Add documentation for review queues and label schemas (#23975, @kriscon-db)
- [Docs] Surface mlflow agent setup in docs (#23859, @joshuawong-db)
- [Docs] Document MLFLOW_STATIC_PREFIX behavior change in migration guide (#23851, @Sanket2329)
- [Docs] Add Colab warning in Quickstart Step 4 (#23831, @Farzah11)
- [Docs] Fix undefined generate_response in tracing docs (#23814, @llljjjwww333)
- [Docs / Tracing] Use CLI for Claude Code plugin install in docs (#23679, @harupy)
- [Docs / Models] Deprecate `validate_serving_input` in favor of `mlflow.models.predict` (#23376, @B-Step62)
- [Docs] Fix incorrect output comment for best_run.info in tracking docs (#23571, @Aksh123100)

Small bug fixes and documentation updates:

#24045, #24042, #24024, #24023, #23969, #23970, #23961, #23964, #23963, #23866, #23729, #23670, #23310, #23294, @B-Step62; #24022, #24019, #23937, #23758, #23737, #23735, #23605, #23579, #23545, #23511, #23526, @aaronteo-db; #24025, #24003, #23996, #23915, #23912, #23882, @kevin-lyn; #23910, #23994, #23990, #23974, #23984, #23934, #23935, #23946, #23938, #23931, #23925, #23921, #23924, #23846, #23926, #23844, #23886, #23887, #23885, #23884, #23878, #23879, #23876, #23875, #23807, #23804, #23801, #23799, #23795, #23604, #23599, #23613, @kriscon-db; #23997, #23834, #23853, #23823, #23780, #23630, #23614, @joshuawong-db; #23947, #23920, #23858, #23848, #23845, #23841, #23840, #23838, #23837, #23803, #23827, #23826, #23824, #23806, #23802, #23798, #23796, #23788, #23595, #23776, #23764, #23745, #23743, #23742, #23740, #23739, #23718, #23711, #23710, #23708, #23700, #23699, #23697, #23684, #23677, #23672, #23671, #23669, #23668, #23667, #23666, #23663, #23653, #23644, #23643, #23639, #23640, #23638, #23636, #23632, #23631, #23626, #23625, #23618, #23606, #23596, #23588, #23585, #23582, #23581, #23580, #23576, #23573, #23567, #23566, #23565, #23563, #23558, #23553, #23552, #23523, #23506, #23498, @harupy; #23893, @debu-sinha; #23722, @kishor-rkrishnan; #23833, #23741, #23732, #23727, @TomeHirata; #23769, @mprahl; #23589, @charlesverge; #23690, @pvelayudhan; #23658, @copilot-swe-agent; #23540, @jamesbraza

## 3.13.0 (2026-05-29)

MLflow 3.13.0 includes several major features and improvements

### Major New Features

- **🔐 [Role-Based Access Control & Admin UI](https://mlflow.org/docs/latest/self-hosting/security/role-based-access-control)**: A full RBAC system with reusable roles and workspace-scoped grants, plus a new web Admin UI for managing users, roles, and permissions on self-hosted MLflow.
- **🗄️ [Trace Retention & Auto Archival](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/archive-traces)**: Automatically move aged trace span data out of your SQL backend into object storage (e.g. S3) while keeping every trace fully readable in the UI and APIs.
- **🤖 [One-click observability & governance for coding agents](https://mlflow.org/docs/latest/genai/governance/ai-gateway/coding-agents/)**: Onboard Claude Code, OpenAI Codex, or Gemini CLI to the AI Gateway in one click for tracing, usage tracking, budgets, and guardrails.
- **✨ [New engines for MLflow Assistant](https://mlflow.org/docs/latest/genai/getting-started/try-assistant/)**: Run MLflow Assistant on a local Ollama model, the OpenAI Codex CLI, or any MLflow AI Gateway endpoint, in addition to Claude Code.
- **☸️ [Helm chart for Kubernetes](https://mlflow.org/docs/latest/self-hosting/kubernetes-helm)**: An official, production-ready Helm chart for deploying the MLflow tracking server to any Kubernetes cluster.
- **🌐 [Hermes Agent support](https://mlflow.org/docs/latest/genai/governance/ai-gateway/coding-agents/hermes-agent)**: Route the Hermes Agent runtime through the AI Gateway and capture its end-to-end traces in MLflow over OpenTelemetry.
- **🪵 [Span log levels](https://mlflow.org/docs/latest/genai/tracing/app-instrumentation/logging)**: Python-`logging`-style severity levels on spans, with a "Minimum log level" filter in the trace UI to hide low-level noise.

### Breaking Changes

- The permission system has been overhauled into a unified Role-Based Access Control model. The legacy per-resource permission tables, REST endpoints, and client methods are removed and replaced by roles backed by `role_permissions`, `default_permission` now acts as a floor rather than an override, and a workspace `USE` grant is sufficient to create experiments and registered models. Code that relied on the old per-resource permission APIs must migrate to the new role-based APIs. (#22855, #22859, #22941, #23337, #23379, @PattaraS)
- MLServer is no longer available as a pyfunc serving backend. The previously deprecated `enable_mlserver` option has been removed, so `mlflow models serve` always uses the built-in scoring server. (#23356, @harupy)
- `mlflow autolog claude` no longer installs the old Python autolog hook; Claude Code tracing is now provided by the official Claude plugin, which must be installed separately. (#23339, @B-Step62)
- The default optimizer used by `judge.align()` is now MemAlign, so existing alignment workflows may produce different judges than before unless an optimizer is passed explicitly. (#23254, @veronicalyu320)
- Pointing the tracking or model registry store at a local file-system path now raises an error by default; set `MLFLOW_ALLOW_FILE_STORE=true` to keep using a file-based store. (#22773, @harupy)

### Other Assorted Features & Improvements:

- [Gateway] Support AI Gateway as a backend of MLflow Assistant (#23559, @B-Step62)
- [UI] Make admin pickers target the workspace they're granting into (#23543, @PattaraS)
- [UI] Bring direct-grant picker to parity with role picker (#23420, @PattaraS)
- [UI] Cherry-pick: Add OpenAI Codex CLI as assistant provider (#22566) (#23517, @B-Step62)
- [Tracing] Support settings.local.json for Claude Code tracing config (#23285, @Gkrumbach07)
- [UI] Add coding-agent endpoint creation flow in AI Gateway UI (#23430, @TomeHirata)
- [Tracking / UI] Unified per-user permission APIs: `grant` / `revoke` / `get` / `list` under `/mlflow/users/permissions/*` (#23247, @PattaraS)
- [Evaluation / Tracing] Add `mlflow.genai.test_agent` for automated agent stress-testing (#22990, @serena-ruan)
- [Gateway] Add /gateway/proxy/{endpoint_name}/{path} raw proxy endpoint (#23330, @TomeHirata)
- [UI] Add Ollama as assistant provider (#22098, @SuperSonnix71)
- [Model Registry / Tracking] feat(tracking): Add reader/writer instance routing for database replicas (#22910, @ravidarbha)
- [Tracing / Tracking] Add workspace trace archival configuration plumbing (#22164, @HumairAK)
- [Prompts / Tracking] Promote `prompt` to a first-class RBAC `resource_type` (#23248, @PattaraS)
- [Tracing] Publish claude code integration as a plugin and add a setup wizard. (#23218, @B-Step62)
- [UI] Forward Usage tab MetricsFilter metric filters to chart View traces links by translating to Traces page URL DSL (#23239, @aaronteo-db)
- [Tracing] Claude Code Agent Typescript (#20414, @joelrobin18)
- [UI] Adding metric filter component for Experiment Usage tab (#23120, @aaronteo-db)
- [Tracing] Add `Link` entity and `LiveSpan.add_link()` for OpenTelemetry Span Links (#22797, @khaledsulayman)
- [Docs / Evaluation] Add Google ADK and third-party scorers (#22299, @debu-sinha)
- [UI] Open `/admin` to workspace managers (scoped per their workspace) (#23086, @PattaraS)
- [Tracing] Trace `Runner.run_streamed()` in OpenAI Agents SDK autolog (#22962, @ktrk115)
- [Tracking] Feature/sagemaker build network option (#22996, @pdifranc)
- [Docs / Tracing / UI] Add log levels for Trace Spans with UI switch to filter (#23017, @rrtheonlyone)
- [Tracing / UI] Improve trace page empty state onboarding with setup and code blocks (#22533, @vivian-xie-db)
- [Tracing / Tracking] Add UC traces upsell message for set_experiment calls on Databricks (#23038, @xsh310)
- [Server-infra / UI] [Admin-UI-3/4] Add Platform Admin pages (#22929, @PattaraS)
- [UI] [Admin-UI-2/4] Add /account page and bottom-left account widget (#22973, @PattaraS)
- [Build] Add Helm charts for deploying mlflow to kubernetes cluster (#21973, @WeichenXu123)
- [Tracking] Fix Databricks unified auth support when MLFLOW_ENABLE_DB_SDK=true (#20599, @vb-dbrks)
- [Tracking] [Admin-UI-1/4] Add backend auth endpoints (#22928, @PattaraS)- [Evaluation] Support multiple assessments per trace in MemAlign optimizer (#22846, @veronicalyu320)
- [Docs / Model Registry / Prompts] Include `workspace` in webhook delivery envelopes when workspaces are enabled (#22873, @copilot-swe-agent)
- [Server-infra] Seed default RBAC roles and grant creator on workspace creation (#22857, @PattaraS)

Bug fixes:

- [UI] Warn on submit with an unsaved direct-grant draft (#23612, @PattaraS)
- [Tracing] Clear archive-now requests for non-archivable leftovers (#23655, @HumairAK)
- [Tracking] Forward MLflow client telemetry from inside Databricks workloads (#23483, @smoorjani)
- [UI] Drop the vestigial `directPermissions` parallel pass; hide synthetic `__user_<id>__` roles on Account/UserDetail (#23578, @PattaraS)
- [Gateway] Tighten response format JSON schema type (#23290, @fenil210)
- [Tracking] fix(tracking): return `<console>` for `mlflow.source.name` when `sys.argv[0]` is empty (#23352, @xodn348)
- [Scoring] Fix UnicodeEncodeError on artifact download with non-ASCII filename (#23241, @1fanwang)
- [Artifacts / UI] Preserve pdfjs-dist bundles in webpack build (`craco.config.js`) (#23349, @B-Step62)
- [Tracking] Improve misleading DB SDK auth error (#23374, @B-Step62)
- [Tracing] Make `mlflow.get_trace` V4 retry policy configurable (#23443, @artjen)
- [Tracking] Release `_post_import_hooks_lock` before firing hooks (#23466, @harupy)
- [Model Registry / Prompts] RBAC: extend `prompt` resource_type to after-request handlers (#23426, @PattaraS)
- [Evaluation] Surface mlflow version mismatch when deserializing scorers (#23215, @smoorjani)
- [Tracing] Ship compiled `dist/` in @mlflow/mlflow-openclaw so `openclaw plugins install` works (#23220, @B-Step62)
- [Tracing] Fix ended `LiveSpan` state mutation (#23152, @SahilKumar75)
- [Gateway] Fix `AmazonBedrockProvider._build_converse_kwargs` tool-call history and validation for Bedrock Converse (#23223, @copilot-swe-agent)
- [UI] fenil-fix: experiment name error (#23199, @fenil210)
- [Tracking] Add workspace isolation on scorers when creating a guardrail (#23115, @mprahl)
- [Evaluation] [Security] Add `MLFLOW_ALLOW_PICKLE_DESERIALIZATION` guard to `PickleEvaluationArtifact` (#23183, @TomeHirata)
- [UI] Fix `getExperimentNameValidator` showing incorrect "deleted state" error for active experiments (#23169, @copilot-swe-agent)
- [Tracking] Fix `runs:/<run_id>/<model_name>` loading by resolving logged-model artifacts via `models:/<model_id>` (#23130, @copilot-swe-agent)
- [Gateway] Fix Vertex AI gateway to use Anthropic API format for Claude models (#23175, @TomeHirata)
- [Tracing] Fix invalid stop-hook command when using `pixi` environment manager (#23030, @copilot-swe-agent)
- [Gateway] Fix MySQL-incompatible `NULLS LAST` syntax in `list_endpoint_guardrail_configs` (#23168, @copilot-swe-agent)
- [Evaluation] `gateway`: honor Anthropic `api_base` from secret `auth_config` (#23167, @copilot-swe-agent)
- [Gateway] Fix nested array items being stripped from function tool schemas (#23053, @shyamspr)
- [Tracing / Tracking] Fix OTLP trace ingestion: double-encoded request ID and missing trace tags (#23067, @sairavuri-sudo)
- [Gateway] Add per-image/video/audio pricing to `amazon.nova-2-multimodal-embeddings-v1:0` in Bedrock catalog (#23117, @copilot-swe-agent)
- [Evaluation] Skip re-alignment of unchanged traces in `MemAlignOptimizer` (#23008, @veronicalyu320)
- [Tracing] Fix trace API authorization vulnerability (#23014, @TomeHirata)
- [Models] Fix `sentence_transformers` pyfunc predict for v5.4+ (#23108, @harupy)
- [Tracing / UI] Fix grouped trace session counts in the UI (#23012, @lavaFreak)
- [Tracing] Fix Azure OpenAI streaming usage tracing (#23036, @Genmin)
- [Tracing] Add `session_count` trace metric for grouped traces (#23011, @lavaFreak)
- [Evaluation] Fix `gateway_adapter` not forwarding workspace header to judge endpoints (#23047, @sairavuri-sudo)
- [Scoring] Use `TaskContext.artifactDir` to get the correct unpacked artifacts directory (#22969, @WeichenXu123)
- [Models / Tracking] Add `MLFLOW_SKIP_PIP_REQUIREMENTS_CHECK` env var to bypass pip validation in air-gapped environments (#22920, @copilot-swe-agent)
- [Tracking] Aggregate role-based grants in workspace-level permission checks (#22954, @PattaraS)
- [UI] Fix unclickable "View logs for this period" link in `ScrollableTooltip` when many data series are shown (#22917, @copilot-swe-agent)
- [Tracking] Fix `delete_user` FK constraint failure when user has dependent rows (#22922, @PattaraS)
- [Tracing] Preserve cache_read tokens in `@mlflow/claude-code` TypeScript plugin for cache observability (#22906, @dgokeeffe)
- [Tracing] Add OpenClaw tracing plugin (#22717, @B-Step62)
- [UI] Fix uncaught rejection in `CreateBudgetPolicyModal` submit (#22903, @PattaraS)

Documentation updates:

- [Tracing] Clarify trace archival max-traces behavior. (#23656, @HumairAK)
- [Docs] docs: fix admonition rendering broken by Docusaurus 3.10 (#23635, @B-Step62)
- [Docs / Tracing] Refresh Claude Code tracing docs and split Claude Agent SDK page (#23633, @B-Step62)
- [Tracing] Document trace archival setup and behavior. (#23371, @HumairAK)
- [Docs] docs: add Role-Based Access Control page; refresh permissions docs (#23133, @PattaraS)
- [Docs] Update `codex.mdx` to use Codex `openai_base_url` config (CLI + `~/.codex/config.toml`) (#23272, @copilot-swe-agent)
- [Docs] Fix `ANTHROPIC_BASE_URL` example in Claude Code gateway docs (#23269, @copilot-swe-agent)
- [Docs] Add trace integrations docs for n8n and Openweb UI (#23249, @WeichenXu123)
- [Docs / Tracing] Docs: add Hermes Agent AI Gateway and tracing guides (#23216, @B-Step62)
- [Docs] Fix webhook auth endpoint placeholders in `basic-http-auth.mdx` (#23198, @copilot-swe-agent)

Small bug fixes and documentation updates:

#23637, #23405, #23181, #23673, #23659, #23293, #23440, #23441, #23127, #23182, #23179, #23180, #22992, @B-Step62; #23557, @AayushShah-904; #23594, #23592, #23583, #23496, #23417, #23415, #23414, #23413, #23412, #23410, #23409, #23408, #23407, #23406, #23399, #23398, #23452, #22861, #22933, #22888, @PattaraS; #23531, #23282, #23281, #23280, #23279, #23278, #23277, #23276, #23275, #23274, #23173, #23189, #23174, #23171, @TomeHirata; #23495, #23447, #23448, #23422, #23360, #23322, #23316, #23313, #23085, #23304, #23268, #23084, @kriscon-db; #23494, #23493, #23489, #23473, #23470, #23468, #23467, #23463, #23461, #23459, #23462, #23457, #23454, #23450, #23449, #23427, #23428, #23424, #23411, #23395, #23391, #23390, #23388, #23387, #23386, #23385, #23383, #23380, #23381, #23373, #23372, #23361, #23357, #23354, #23351, #23348, #23343, #23342, #23331, #23321, #23320, #23318, #23315, #23307, #23297, #23288, #23286, #23283, #23262, #23264, #23256, #23260, #23255, #23240, #23228, #23234, #23233, #23230, #23227, #23207, #23203, #23206, #23197, #23187, #23185, #23177, #23166, #23157, #23156, #23154, #23155, #23153, #23149, #23148, #23143, #23142, #23141, #23140, #23135, #23134, #23132, #23131, #23129, #23126, #23123, #23122, #23118, #23112, #23110, #23107, #23105, #23093, #23090, #23010, #23088, #22999, #22998, #22988, #22989, #22987, #22986, #22981, #22975, #22960, #22958, #22602, #22937, #22923, #22912, #22907, #22908, #22898, #22894, #22893, #22892, #22889, #22887, #22886, @harupy; #23423, #23464, #23287, @aaronteo-db; #23368, @ynachiket; #23366, @mprahl; #23363, #23333, #23136, #23005, #22777, #22934, #22605, #22497, #22256, @HumairAK; #22832, @james-fletcher-db; #23214, @SomtochiUmeh; #23224, #23103, #23101, #22959, #22924, @copilot-swe-agent; #22977, @4binas; #22961, #22955, @serena-ruan; #22865, @iis-MarkKuang; #22799, @artjen

## 3.12.0 (2026-05-04)

MLflow 3.12.0 includes several major features and improvements

### Major New Features

- **🖼️ Multimodal Tracing**: Users can now store multimodal content in tracing spans as artifact attachments instead of inline binary data. We've also patched the UI to support the new mlflow-attachment:// style URI, with rich rendering available for PDFs, audio, and images.
- **🤖 Codex, Gemini, Qwen coding agent tracing support**: Similar to our Claude Code tracing integration, we've now added support for the Codex, Gemini, and Qwen coding agent platforms as well!
- **🛡️ Gateway guardrails**: You can now set guardrails on your gateway endpoints to prevent unsafe or non-compliant model inputs and outputs. Try it out in the MLflow UI!
- **⚡ Trace table pagination**: The traces tab is now paginated, rather than fetching all traces up to a limit of 1000. This improves initial load time, and makes the page feel more responsive overall.

### Breaking Changes

- [Scoring] Deprecate `enable_mlserver` in pyfunc serving backend (#22994, @B-Step62)

### Other Assorted Features & Improvements:

- [UI] Add coding agents section to AI Gateway quick start (#23006, @TomeHirata)
- [Tracing] feat: record caller in gateway traces from request headers (#22926, @TomeHirata)
- [] Run guardrails on passthrough endpoints; skip `response_format` for non-chat payloads (#22856, @TomeHirata)
- [] Gateway: preserve client auth header for subscription-based CLI tools (`claude-cli`, `Codex-Desktop`, `GeminiCLI`) (#22915, @TomeHirata)
- [Tracing] Expose Codex and Qwen Code hooks as installable CLI binaries (#22853, @kriscon-db)
- [Tracking / UI] Add Portkey as a supported AI Gateway provider (#22830, @sairavuri-sudo)
- [Tracking] Cache successful basic-auth credential checks to eliminate per-request PBKDF2 (#22817, @PattaraS)
- [] Add `last_updated_at` field to model catalog entries (#22838, @copilot-swe-agent)
- [Evaluation] Enable third-party scorer registration in OSS MLflow (#22634, @smoorjani)
- [] Add platform-side telemetry fields to Gateway invocation and budget events (#22557, @PattaraS)
- [Tracing] Auto-start SQL warehouse before V4/V5 MLflow tracing calls (#22798, @artjen)
- [Tracing] Migrate Claude Code tracing to TypeScript-based plugin for simpler installation and runtime handling. (#22338, @B-Step62)
- [Tracing] Add TypeScript Qwen Code tracing via Stop hook (#22411, @kriscon-db)
- [] Support `model_kwargs` in DeepEval scorers for LLM parameter control (#22494, @debu-sinha)
- [] Add Application Default Credentials auth mode for Vertex AI gateway (#22754, @harupy)
- [UI] Reorganize Settings into section-based routing with sub-sidebar navigation (#22743, @serena-ruan)
- [Tracing] Add TypeScript Codex CLI tracing via `notify` hook (#22410, @kriscon-db)
- [Tracing / UI] Add Share button to trace detail view (#22608, @alkispoly-db)
- [Docs / Models] Add `mlflow.diffusers` flavor for diffusion model LoRA adapters (#22253, @Rasaboun)
- [Tracing] Add size limit for trace attachments (#22575, @kriscon-db)
- [Tracing] Add `GeminiCliTranslator` for Gemini CLI OTLP span type mapping (#22409, @kriscon-db)
- [Tracing] Add JSON OTLP encoding support for trace ingestion (#22408, @kriscon-db)
- [Tracing] Extract `service.name` from OTLP resource attributes for usage telemetry (#22407, @kriscon-db)
- [Tracing] Add MLflow tracing spans to guardrail execution in gateway (#22581, @TomeHirata)
- [Tracing / UI] Add rendering size guards for large media content (#22574, @kriscon-db)
- [Tracking] #21037 Add presigned upload URL endpoint for S3 artifact uploads (#21039, @henishborad)
- [UI] Add Guardrails tab to endpoint editor (#22360, @TomeHirata)
- [UI] Add click-to-expand modal for trace attachment images (#22461, @kriscon-db)
- [UI] Enhance Gateway quick start cards with logos, multi-model options, and compact variant (#22513, @xq-yin)
- [Tracing] Add @mlflow/vercel for better Vercel AI SDK tracing in Databricks UC (#22105, @dbrx-euirim)
- [UI] [UI] Refactor API keys page: bulk delete, inline drawer editing, consistent list pattern (#22485, @xq-yin)
- [] Add `Guardrail` base class and `JudgeGuardrail` implementation (#21964, @TomeHirata)
- [Tracing] Add multimodal demo traces with synthetic image and audio data (#22465, @kriscon-db)
- [] [FR] #22217 Add configurable provider allow/deny list to AI Gateway (#22291, @etirelli)
- [UI] [UI] Add bulk duplicate and delete actions to AI Gateway endpoints table (#22404, @xq-yin)
- [UI] Redesign endpoint details model section with unified Model card (#22376, @xq-yin)
- [] Add `X-MLflow-Gateway-Duration-Ms` and `X-MLflow-Gateway-Overhead-Duration-Ms` response headers (#22229, @PattaraS)
- [UI] Redesign AI Gateway endpoint details: Overview tab, starter code, and Try in Browser (#22284, @xq-yin)
- [] Add guardrail proto definitions, server handlers, and REST store (#21962, @TomeHirata)
- [Build] Add `aiohttp` as a core dependency of `mlflow` (#22189, @TomeHirata)
- [] Add gateway guardrail DB layer: schema, store methods, and tests (#21960, @TomeHirata)
- [UI] Add quick-start template cards to AI Gateway empty state (#22249, @xq-yin)
- [Tracing / UI] Add freeform Notes section to trace assessments pane (#21676, @smoorjani)
- [Tracing / UI] [UI] Improve traces table visual design and UX (#20424, @ridgupta26)
- [UI] Improve Image Grid chart UX for multi-run image comparison (#22118, @Rasaboun)
- [Models] Add `base_model_path` parameter to save PEFT adapter-only with local base model reference (#22052, @rpathade)
- [Tracking] Add `mlflow db move-resources` command to move resources between workspaces (#21263, @mprahl)
- [Tracking] feat(tracking): Add composite index on metrics (run_uuid, key, step) (#21727, @ravidarbha)

Bug fixes:

- [Tracing / Tracking] Redact presigned URL credentials in urllib3 retry logs (#22995, @B-Step62)
- [Tracing] Fix assessment logging silently dropped in distributed tracing (#22963, @serena-ruan)
- [] Filter `_list_budget_windows` results by active workspace when request is workspace-scoped (#22885, @copilot-swe-agent)
- [Models / Scoring] Fix uv custom index URLs omitted from model `requirements.txt` (#22921, @serena-ruan)
- [Tracing / UI] Set `mlflow.message.format` on gateway passthrough spans to enable Chat tab (#22916, @TomeHirata)
- [Server-infra] Add RBAC regression tests + gateway validator fix (#22862, @PattaraS)
- [Server-infra] Include role-based grants in `list_accessible_workspace_names` (#22864, @PattaraS)
- [Tracing] Preserve cache_read tokens in claude_code tracing for cache observability (#22683, @dgokeeffe)
- [Tracing] Fix `InferenceTableSpanProcessor` init for opentelemetry-sdk 1.41.0 (#22867, @harupy)
- [UI] Fix audio artifact viewer failing in non-default workspaces (#22811, @harupy)
- [Tracking] Fix O(n^2) body buffering in `WSGIMiddleware` for large uploads (#22729, @harupy)
- [Tracking] Propagate `workspace_id` as `X-Databricks-Org-Id` header for SPOG support (#22554, @B-Step62)
- [UI] Fix sessions pagination not auto-loading after virtualizer settles (#22808, @daniellok-db)
- [Tracing] Fix `_get_token_usage` dropping zero-valued token counts (#22748, @copilot-swe-agent)
- [Tracing] Fix `_get_token_usage` dropping cache token fields (#22818, @harupy)
- [UI] Remove rendering size guards from artifact image and video views (#22816, @kriscon-db)
- [UI] Disable `Create Guardrail` in `AddGuardrailModal` until a `Guardrail Model` endpoint is selected (#22766, @copilot-swe-agent)
- [UI] Disable `Guardrails` tab in `EditEndpointFormRenderer` when `endpoint.experiment_id` is null, refresh i18n messages, and fix JS type-check follow-ups (#22757, @copilot-swe-agent)
- [] Fix OPENAI_API_KEY requirement when guardrails use gateway:/ judge model (#22769, @TomeHirata)
- [Tracking] Fix ABFSS URI double-encoding in `_parse_abfss_uri` (#22759, @artjen)
- [UI] Persist immediate gateway usage-tracking updates and preserve dirty edits in `useEditEndpointForm` (#22734, @copilot-swe-agent)
- [] Fix Vertex AI gateway `global` location handling for Gemini 3 models (#22696, @harupy)
- [Tracing] Fix `ValueError: Circular reference detected` crash in `dump_span_attribute_value` (pydantic_ai autolog) (#22693, @barry3406)
- [Tracing] Add Bedrock Converse models to model catalog (#22515, @ajgassner)
- [Tracing] Fix incorrect cost calculation for Anthropic cached requests (#22516, @ajgassner)
- [UI] Disable Create button when experiment name is empty (#22649, @ssam18)
- [Tracing] Fix `AsyncHttpxClientWrapper` `AttributeError` by avoiding `deepcopy` in `TraceJSONEncoder` (#22742, @harupy)
- [Evaluation] Fix JSON parsing failure for judge model responses containing newlines (#22736, @harupy)
- [Evaluation] Fix non-ASCII characters being escaped in judge template variables (#22728, @harupy)
- [Tracking] Fix pandas 3.x `datetime64` resolution compatibility in `cast_df_types_according_to_schema` (#22705, @copilot-swe-agent)
- [Tracing] Fix conversation simulator adding wrapper span that breaks custom scorers (#21321, @B-Step62)
- [] Fix Bedrock tool-use chat response parsing (#22677, @lavaFreak)
- [UI] Fix AI Gateway provider dropdown by flattening OpenAI / Azure OpenAI (#22701, @harupy)
- [Evaluation / Tracing] Preserve `predict_fn` signature in simulation turn tracing (#22610, @rogalski)
- [Tracing / Tracking] fix: Extract `cached_tokens` in OpenAI streaming responses to correct cost tracking (#22620, @Rishabh-git10)
- [Tracing / UI] Auto-select first endpoint and API key in issue detection modal (#22633, @serena-ruan)
- [Model Registry] Use SQL `MAX()` in `create_model_version` instead of loading all rows (#22635, @neolunar7)
- [Tracing] Add modality/tool pricing extraction to `dev/update_model_catalog.py`, backfill `anthropic.json` / `gemini.json`, and skip `reasoning` modality pricing (#22699, @copilot-swe-agent)
- [Tracing] Fix pydantic-ai `run_stream_sync` autologging broken by `AgentSpec` forward reference in `_returns_sync_streamed_result` (#22666, @copilot-swe-agent)
- [UI] Unify execution duration cell rendering in session header rows (#22631, @daniellok-db)
- [] Implement guardrail execution in gateway API handlers (#22306, @TomeHirata)
- [Tracing / Tracking] Fast-path trace-id search in frontend to avoid `spans.content` scan (#22433, @harupy)
- [UI] Fix tag cutoff in prompts table (#22507, @nananosirova)
- [Scoring] Fix pandas 3.0 `StringDtype` mismatch in `cast_df_types_according_to_schema` (#22537, @copilot-swe-agent)
- [Tracing] Fix exception propagation in `@mlflow.trace` within `@trace_disabled` context (#22501, @harupy)
- [UI] [UI] Show header and breadcrumb on gateway usage page when no endpoints exist (#22445, @xq-yin)
- [Model Registry] Fix performance degradation for single-tenant installation (#22405, @abaland)
- [UI] Render attachments inline in Details & Timeline span view (#22451, @kriscon-db)
- [UI] Skip markdown rendering for oversized chat content to prevent browser freezes (#22464, @kriscon-db)
- [UI] Render attachment images embedded in complex JSON structures (#22462, @kriscon-db)
- [UI] Handle `input_file` content type in Responses API chat rendering (#22466, @kriscon-db)
- [UI] Fall back to OpenAI parser for LangChain traces with OpenAI-format data (#22456, @kriscon-db)
- [UI] Combine multi-part Responses API input into a single chat message (#22459, @kriscon-db)
- [UI] Render text content before audio parts in chat messages (#22460, @kriscon-db)
- [Tracing] Handle Gemini SDK bytes repr format in `inline_data` extraction (#22453, @kriscon-db)
- [UI] Show all output fields alongside attachment renderings in summary view (#22449, @kriscon-db)
- [UI] Handle single dict `contents` in Gemini chat input normalization (#22455, @kriscon-db)
- [UI] Fix audio player not loading on first render in attachment view (#22450, @kriscon-db)
- [UI] Allow Gemini chat rendering when `role` field is omitted (#22454, @kriscon-db)
- [Evaluation] Add server side check for registering custom scorer (#22381, @WeichenXu123)
- [UI] [UI] Cache gateway provider/model queries to eliminate redundant fetches (#22440, @xq-yin)
- [Tracing] Eager-load trace relationships in `search_traces` (#22431, @harupy)
- [Model Registry] Fix cross-workspace `copy_model_version` failure caused by `get_logged_model` call (#22262, @TomeHirata)
- [UI] [UI] Fix endpoint details to display all API keys for multi-model endpoints (#22406, @xq-yin)
- [UI] Fix tag cutoff in experiments table (#21871, @nananosirova)
- [Tracking] Fix `rename_experiment` in `SqlAlchemyStore` to enforce 500-char name limit (#22418, @copilot-swe-agent)
- [Tracking] Fix download_artifacts and list_artifacts returning wrong status for missing artifacts (#22310, @Karim-siala)
- [Docs / Tracing] Enable async trace logging by default for OSS MLflow (#22304, @PattaraS)
- [UI] Show Save/Cancel buttons only when endpoint has unsaved changes (#22367, @xq-yin)
- [UI] Remove `mp4` from `AUDIO_EXTENSIONS` to fix video artifact preview (#22350, @copilot-swe-agent)
- [Evaluation] Fix `MetaPromptOptimizer` failing on prompts with no template variables (#22301, @alkispoly-db)
- [Prompts / UI] Fix misleading placeholder text in `PromptsListFilters` (#22321, @copilot-swe-agent)
- [Evaluation] Fix `make_judge` with `bool`/numeric types not reporting aggregated metrics in `evaluate()` (#22302, @alkispoly-db)
- [UI] Fix dark mode CSS not consistently applied in compare runs page (#22254, @DaoDaoNoCode)
- [Tracking] Fix 500 error in `start_trace` when merging traces with existing metrics (#22257, @alkispoly-db)
- [Model Registry / Tracing / Tracking] Fix `_all_tables_exist` to derive `expected_tables` from `Base.metadata` dynamically (#22128, @copilot-swe-agent)
- [UI] Hide 'Show more columns' button when runs are selected (#21867, @nananosirova)
- [Evaluation] Support `T | None` as top-level `feedback_value_type` in `make_judge` (#22201, @copilot-swe-agent)
- [UI] Fix dataset details drawer: local source display, profile parsing, broken link (#22143, @Rasaboun)
- [Tracking] Fix `--static-prefix` not applied to `/api/` REST routes (#22159, @TomeHirata)
- [Tracing / Tracking] Map user.id span attribute to mlflow.trace.user during OTel ingestion (#22150, @ajgassner)

Documentation updates:

- [Docs] Docs: Add AI Gateway CLI Tools pages (Claude Code, Codex, Gemini CLI) (#22918, @TomeHirata)
- [Docs / Tracing / UI] Add documentation for Codex CLI, Gemini CLI, and Qwen Code tracing (#22412, @kriscon-db)
- [Docs] Add Live Demo documentation page for demo.mlflow.org (#22840, @serena-ruan)
- [Docs] Docs: Adds Middleware in the tracing section for integrated observability platforms (#22791, @luharshekhar2000-dot)
- [Docs / UI] Rename guardrail stage terminology to `Pre-LLM` / `Post-LLM` across `guardrail_utils.py`, Gateway API, UI, docs, and `guardrailValidation.ts` (#22767, @copilot-swe-agent)
- [Docs] Fix `EvaluationDataset` type references in GenAI datasets docs (#22761, @harupy)
- [Docs] docs: add guardrails documentation for AI Gateway (#22577, @TomeHirata)
- [] Allow different PGPORT in docker compose (#22646, @riklopfer)
- [Docs] Remove `docs/docs/genai/governance/ai-gateway/legacy/*` and redirect legacy AI Gateway routes to `ai-gateway/index` (#22579, @copilot-swe-agent)
- [Docs] Remove unused parameter from `invocation()` function example in manual tracing docs (#22524, @prithvipal)
- [Docs] Document `uv run --frozen` flag for offline/no-network usage in `CLAUDE.md` (#22505, @copilot-swe-agent)
- [Docs] Add documentation for multimodal trace attachments (#21783, @kriscon-db)
- [Docs] Add AI Gateway Performance & Benchmarks docs page (#22390, @copilot-swe-agent)
- [Docs] Update changelog for 3.11.0 release (#22394, @WeichenXu123)

Small bug fixes and documentation updates:

#22993, #22978, #21482, #21321, #22559, #21319, #22483, #22346, #22091, @B-Step62; #22919, #22925, #22854, #22821, #22786, #22820, #22615, #22819, #22781, #22703, #22565, #22200, #22193, @serena-ruan; #22869, #22863, #22843, #22839, #22837, #22815, #22765, #22762, #22749, #22708, #22486, #22481, #22471, #22401, #22366, #22278, #22281, @harupy; #22848, #22775, #22764, #22763, #22772, #22527, #22435, #22358, #22357, #22356, #22355, #22261, #22259, #22202, #22234, #22243, @TomeHirata; #22824, @vinh412; #22805, #22804, #22803, #22802, #22801, #22800, #22447, #22632, #22735, #22697, #22691, #22508, #22628, #22567, #22482, #22441, #22273, #22272, #22190, #22434, #22154, #22147, #22144, #22268, #22241, #22187, #22074, @daniellok-db; #22557, #22722, #22807, #22721, #22558, #22589, #22319, #22145, #21789, @PattaraS; #22825, #22783, #22789, #22787, #22784, #22782, #22757, #22771, #22770, #22758, #22756, #22755, #22744, #22737, #22715, #22718, #22714, #22713, #22711, #22710, #22707, #22704, #22700, #22692, #22686, #22690, #22689, #22688, #22684, #22685, #22682, #22670, #22669, #22668, #22667, #22664, #22663, #22662, #22655, #22657, #22659, #22601, #22580, #22578, #22576, #22563, #22550, #22549, #22548, #22547, #22545, #22544, #22541, #22540, #22539, #22538, #22511, #22532, #22529, #22528, #22526, #22523, #22525, #22519, #22518, #22517, #22514, #22512, #22509, #22510, #22506, #22504, #22490, #22488, #22480, #22478, #22477, #22470, #22468, #22443, #22438, #22436, #21203, #22417, #22403, #22413, #22399, #22395, #22391, #22392, #22388, #22379, #22348, #22347, #22343, #22341, #22342, #22340, #22339, #22337, #22330, #22329, #22328, #22316, #22309, #22305, #22250, #22207, #22204, #22198, #22177, #22174, @copilot-swe-agent; #22795, @rollyjoel; #22629, #22730, #22614, #22573, #22334, #22502, #22448, #22196, #22263, #22186, #22185, #22184, #21956, #22183, #22246, #21955, @kriscon-db; #22627, #22238, @xsh310; #22295, #22212, @smoorjani; #22463, #22370, #22365, #22240, #22226, @xq-yin; #22473, #22439, #22437, @WeichenXu123; #22387, #21419, @mprahl; #22382, #22373, @SeldonAi; #21848, @alkispoly-db; #22160, @amotl

## 3.11.1 (2026-04-07)

MLflow 3.11.1 includes several major features and improvements.

**Major New Features**:

- 🔍 **Automatic Issue Identification**: Automatically identify quality issues in your agent with AI! Use the new "Detect Issues" button in the traces table to analyze selected traces and surface potential problems across categories like correctness, safety, and performance. Issues are linked directly to traces for easy investigation and debugging. [Docs](https://mlflow.org/docs/latest/genai/eval-monitor/ai-insights/detect-issues) (#21431, #21204, #21165, #21163, #21161, @smoorjani, @serena-ruan)
- 💰 **Gateway Budget Alerts & Limits**: Control your AI Gateway spending with configurable budget policies! Set spending limits by time window (daily, weekly, or monthly), receive alerts before hitting limits, and prevent runaway costs with automatic request blocking. The new budget management UI lets you track spending, configure webhooks for notifications, and monitor violations across all your gateway endpoints. [Docs](https://mlflow.org/docs/latest/genai/governance/ai-gateway/budget-alerts-limits) (#21116, #21534, #21569, #21473, #21108, @TomeHirata, @copilot-swe-agent)
- 📊 **Trace Graph View**: Visualize complex trace hierarchies with an interactive graph view! Navigate multi-level trace structures, understand parent-child relationships at a glance, and debug complex systems more effectively with a visual representation of your trace topology. [Docs](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/ui) (#20607, @joelrobin18)
- 🌐 **Native OpenTelemetry GenAI Convention Support**: MLflow now natively supports the OpenTelemetry GenAI Semantic Conventions for trace export! When exporting traces via OTLP with `MLFLOW_ENABLE_OTEL_GENAI_SEMCONV` enabled, MLflow automatically translates them to follow the OTel GenAI semantic conventions, enabling seamless integration with OTel-compatible observability platforms while preserving GenAI-specific metadata. [Docs](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/genai-semconv) (#21494, #21495, @B-Step62)
- 🔧 **OpenCode Tracing Integration**: Debug smarter with OpenCode CLI integration! Track and analyze code execution flows directly from your development workflow, making it easier to identify performance bottlenecks and trace issues back to specific code paths. [Docs](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/opencode) (#20133, @joelrobin18)
- ⚡ **Native UV Support for Model Dependencies**: Automatic dependency inference now supports UV! MLflow automatically detects UV projects and captures exact, locked dependencies from your lockfile when logging models, ensuring reproducible environments. [Docs](https://mlflow.org/docs/latest/ml/model/dependencies) (#20344, #20935, @debu-sinha)
- 🔒 **Pickle-Free Model Serialization**: Enhance security with pickle-free model formats! MLflow now supports safer model serialization using `torch.export` and `skops` formats, with improved controls when `MLFLOW_ALLOW_PICKLE_DESERIALIZATION=False`. Comprehensive documentation guides you through migrating existing models to pickle-free formats for production deployments. [Docs](https://mlflow.org/docs/latest/ml/tracking/pickle-free-models) (#21404, #21188, #20774, @WeichenXu123)

**Breaking Changes**:

- ⚠️ **TypeScript SDK Package Renaming**: The MLflow TypeScript SDK packages have been renamed to use npm organization scoping. If you're using the TypeScript SDK, update your `package.json` dependencies and import statements: `mlflow-tracing` → `@mlflow/core`, `mlflow-openai` → `@mlflow/openai`, `mlflow-anthropic` → `@mlflow/anthropic`, `mlflow-gemini` → `@mlflow/gemini`. All packages are now at version `0.2.0`. (#20792, @B-Step62)
- Remove `MLFLOW_ENABLE_INCREMENTAL_SPAN_EXPORT` environment variable (#22182, @PattaraS)
- Remove `litellm` and `gepa` from `genai` extras (#22059, @TomeHirata)
- Block `/` and `:` in Registered Model names (#21458, @Bhuvan-08)

**Features**:

- [Evaluation] Allow `MetaPromptOptimizer` to work without `litellm` (#22233, @TomeHirata)
- [Tracking] Update Databricks API calls to use new gRPC APIs instead of py4j APIs (#22205, @WeichenXu123)
- [Build] Add `aiohttp` as a core dependency of `mlflow` (#22189, @TomeHirata)
- [Evaluation] Extend `_get_provider_instance` with groq, deepseek, xai, openrouter, ollama, databricks, vertex_ai (#22148, @kriscon-db)
- [UI] Move native providers to non-LiteLLM in gateway UI (#22203, @TomeHirata)
- [Tracing / Tracking] Add trace_location parameter to create_experiment (#22075, @dbrx-euirim)
- [Gateway] Complete Bedrock provider with Converse API support (#21999, @TomeHirata)
- [Gateway] Add native Vertex AI gateway provider (#21998, @TomeHirata)
- [Gateway] Add native Databricks gateway provider (#21997, @TomeHirata)
- [Gateway] Add native Ollama gateway provider (#21995, @TomeHirata)
- [Gateway] Add native xAI (Grok) gateway provider (#21993, @TomeHirata)
- [Tracing] Use bulk upsert in `log_spans()` to eliminate per-span ORM overhead (#21954, @harupy)
- [Tracing] Add builtin `cost_per_token` to remove litellm dependency for cost tracking (#22046, @TomeHirata)
- [Evaluation] Remove LiteLLM hard dependency from the discovery pipeline and judge adapters (#21739, @harupy)
- [Evaluation] Add pipelined predict-score execution for mlflow.genai.evaluate (#20940, @alkispoly-db)
- [Tracing / Tracking] Default trace location `table_prefix` to experiment ID in `set_experiment` (#21815, @danielseong1)
- [Tracking] Add default uvicorn log config with timestamps (#21838, @harupy)
- [Tracing / UI] Add Session ID filter to GenAI traces table filter dropdown (#21794, @daniellok-db)
- [Evaluation / UI] Add Default Credential Chain auth mode for Bedrock/SageMaker in AI Gateway (#21061, @timsolovev)
- [UI] Add multi metric bar chart support (#21258, @RenzoMXD)
- [Tracking] Add TCP keepalive to HTTP sessions to detect stale connections and reduce timeout hangs (#21514, @mobaniha)
- [Evaluation] Add proxy URL support for make_judge (#21185, @yukimori)
- [UI] Improve run group filter to use grouping criteria instead of run IDs (#21072, @daniellok-db)
- [UI] Add tool selector to Tool Calls charts and fix dark mode/sizing (#20865, @B-Step62)
- [UI] Graph View Traces + OpenAI (#20607, @joelrobin18)
- [UI] Show run description in chart tooltip (#21580, @KaushalVachhani)
- [Evaluation / Tracing / UI] Add bulk judge execution from traces table toolbar with status feedback (#21270, @PattaraS)
- [Gateway] Add Redis-backed BudgetTracker for distributed gateway deployments (#21504, @TomeHirata)
- [Tracing / Tracking] Add trace location param to set_experiment (#21385, @danielseong1)
- [Build / Tracking] Add azure extra for Azure Blob Storage support in full Docker image (#21582, @harupy)
- [UI] Add budget violation indicator to gateway budget list page (#21569, @copilot-swe-agent)
- [Evaluation] [5/5] Add discover_issues() pipeline and public API (#21431, @smoorjani)
- [UI] Add Structured Output (JSON Schema) Support to the MLflow Prompts UI (#21394, @kennyvoo)
- [Tracing] Auto-inject tracing context headers in autologging (#21490, @TomeHirata)
- [UI] Add budget alert webhooks UI and fix budgets table borders (#21534, @TomeHirata)
- [Model Registry / Prompts / UI] Add webhooks management UI to settings page (#21483, @TomeHirata)
- [Tracing] Opencode CLI (#20133, @joelrobin18)
- [Models] Add uv_groups and uv_extras params for uv dependency group control (#20935, @debu-sinha)
- [Tracing] Add GenAI Semantic Convention translator for OTLP trace export (#21494, @B-Step62)
- [Tracking] Add polars dataset support to autologging (#21507, @harupy)
- [Tracing] Add mlflow.tracing.context() API for injecting metadata/tags without wrapper spans (#21318, @B-Step62)
- [UI] Add budget dates and current spending for gateway budgets (#21473, @TomeHirata)
- [Tracing / UI] Improve DSPy trace chat view readability (#21296, @B-Step62)
- [UI] Add Kubernetes request auth provider plugin (#21176, @HumairAK)
- [Tracking] Add IS NULL/IS NOT NULL support for tags and params in search_runs (#21283, @TomeHirata)
- [Tracing / UI] Display clickable gateway trace link in trace explorer (#21316, @TomeHirata)
- [UI] Add session selection support with checkbox, actions, and row alignment (#21324, @B-Step62)
- [Models] Add UV package manager support for automatic dependency inference (#20344, @debu-sinha)
- [Evaluation / UI] Add feature flag to control evaluation runs issues panel visibility (#21406, @serena-ruan)
- [Tracing / UI] Add cached tokens display to Token Usage chart (#21295, @TomeHirata)
- [UI] Add budget policies management UI for AI Gateway (#21116, @TomeHirata)
- [UI] Allow multiple judge selection in Run judge on trace modal (#21322, @B-Step62)
- [Docs / Tracking] Add admin-only authorization to webhook CRUD operations (#21271, @TomeHirata)
- [Evaluation / Tracking] Add `SqlIssue` database table for storing experiment issues (#21165, @serena-ruan)
- [Model Registry / Prompts] Support search_prompt_versions in OSS SQLAlchemy store (#21315, @TomeHirata)
- [Evaluation / Tracing / UI] Add issue detection button to traces table toolbar with feature flag (#21204, @serena-ruan)
- [Docs / Tracing / UI] Add inline audio player for input_audio content parts in trace UI (#21302, @TomeHirata)
- [Evaluation / Tracing] Add IssueReference assessment type to store issue links with traces (#21163, @serena-ruan)
- [Evaluation / Tracing] Add issue management protos with create, update, get, and search APIs (#21161, @serena-ruan)
- [UI] Add IS NULL/IS NOT NULL operators for trace tags in search UI (#21280, @TomeHirata)
- [Docs / Tracing] Add IS NULL/IS NOT NULL support for trace tags in search_traces (#21277, @TomeHirata)
- [Tracing] Add steer message tracing support for Claude Code (#21265, @harupy)
- [Models / Tracking] Add support for transformers 5.x (#20728, @KUrushi)
- [Gateway] Add WEEKS to BudgetDurationUnit enum (#21196, @copilot-swe-agent)
- [UI] Add try-it page on Gateway usage example modal (#21077, @PattaraS)
- [Docs / Tracing / Tracking] Add mlflow.otel.autolog() for OTEL-based tracing integrations (Langfuse, Arize/Phoenix) (#20954, @alkispoly-db)
- [Gateway] Add SQL schema and SQLAlchemy CRUD for gateway budget policies (#21108, @TomeHirata)
- [UI] Add global gateway logs tab to usage page (#21126, @TomeHirata)
- [Tracking] [MLflow Demo] Add server availability handling checks (#20349, @BenWilson2)
- [Tracking] [MLflow Demo] Add scorers demo (#20287, @BenWilson2)
- [Docs / Tracking] Add Backblaze B2 artifact repository (`b2://`) (#20731, @jeronimodeleon)
- [Docs / Tracking] Add support for multipart download with presigned URLs for S3 compatible object storages (#20352, @etirelli)
- [Tracing] MCP server expansion (#19830, @joelrobin18)
- [Tracing / UI] Include response body in HTTP error messages with 1000 character limit (#20794, @copilot-swe-agent)

**Bug fixes**:

- [Gateway] Fix `DatabricksProvider` to use OpenAI-compatible endpoint URLs (#22393, @TomeHirata)
- [Evaluation] Fix: use EvalResult.scorer_stats for multi-turn scorer stat aggregation (#22364, @copilot-swe-agent)
- [Scoring / Tracing] Revert "Register `InferenceTableSpanProcessor` alongside `DatabricksUCTableSpanProcessor` in model serving (#22332)" (#22362, @smurching)
- [Scoring / Tracing] Warn when `UCSchemaLocation` destination is set in Databricks model serving (`trace: null`) (#22332, @smurching)
- [Tracing / UI] Support `tool_reference` content blocks in Anthropic Chat UI parser (#22331, @B-Step62)
- [Tracing] Fix online scoring failure when trace spans are stored in artifact repo (#20784, @Mr-Neutr0n)
- [UI] Fix adding a tag with empty value silently failing without user feedback in the Experiments table (#22320, @WeichenXu123)
- [Docs / Models] Bump minimum `uv` version requirement from `0.5.0` to `0.6.10` (#22313, @copilot-swe-agent)
- [Scoring] Fix: exclude Serverless from `use_dbconnect_artifact` path in `spark_udf` (#22300, @franciffu723)
- [UI] Fix assistant crash on unknown CLI message types (#21928, @SuperSonnix71)
- [Tracing / Tracking] Fix mlflow-skinny: guard numpy-dependent imports in mlflow.types (#22211, @Suraj-kumar00)
- [Tracing / UI] Fix dropdown showing wrong selection state before endpoints load in issue detection modal (#22236, @serena-ruan)
- [Tracing] Normalize `get_provider_name()` to align with `model_prices_and_context_window.json` (#22223, @TomeHirata)
- [Tracking / UI] Fix `log_image` with slash-containing keys: replace `#` with `~` as path separator (#22172, @copilot-swe-agent)
- [Evaluation] Fix discovery pipeline `_call_llm_via_gateway` to handle `gateway:/` URIs (#22153, @TomeHirata)
- [UI] Auto-dismiss and fade-out judge run notifications in trace UI (#22137, @copilot-swe-agent)
- [Evaluation / Tracking] Add polars version guard in `polars_dataset.py` to fix import failure with polars<1 (#22085, @TomeHirata)
- [Tracking] Fix `huey_consumer.py` path resolution when venv bin dir is not on `PATH` (#22126, @copilot-swe-agent)
- [UI] Fix sidebar navigation highlighting for run detail pages (#20860, @daniellok-db)
- [Tracing] Lowercase `model_provider` in `calculate_cost_by_model_and_token_usage` (#22134, @TomeHirata)
- [Gateway] Fix misleading `"Discarded unknown message"` log in Anthropic gateway provider (#21942, @copilot-swe-agent)
- [UI] Fix selected run URL param not updating in eval runs table (#22135, @daniellok-db)
- [Tracing / Tracking] Fix trace export DB contention by disabling incremental span export for gateway (#21721, @PattaraS)
- [Tracing / Tracking] Expand session-level assessment filters to return all session traces (#21792, @daniellok-db)
- [Evaluation] Support `inference_params` for built-in scorers (#21943, @debu-sinha)
- [UI] Fix assistant stream killed by unhandled `rate_limit_event` from Claude Code CLI (#22067, @forrestmurray-db)
- [UI] Fix gateway UI not showing custom model name during endpoint edit (#22068, @TomeHirata)
- [Evaluation] Fix Anthropic structured outputs compatibility in gateway adapter (#21922, @harupy)
- [UI] Remove assessment type dropdown and align terminology (#21379, @B-Step62)
- [Tracking] Fix `NextMethod()` S3 dispatch error in R `mlflow_get_run_context` (#21957, @daniellok-db)
- [Models / Tracking] Enforce auth on logged model artifact download AJAX endpoint (#21708, @B-Step62)
- [Scoring] Fix tar path traversal vulnerability in `extract_archive_to_dir` (#21824, @TomeHirata)
- [Scoring] Fix Starlette 1.0 compatibility in `mlflow/pyfunc/scoring_server/__init__.py` (#21908, @copilot-swe-agent)
- [Tracing] [TS SDK] Port smart preview truncation from Python SDK (#21826, @B-Step62)
- [UI] Fix trace drawer width using context instead of prop drilling (#21830, @B-Step62)
- [UI] fix: use both registrations and tags for consistent registered model display (#20671) (#21555, @s-zx)
- [Tracking] Fix autologging overwriting user's `warnings.showwarning` handler (#21707, @mango766)
- [Tracing] Remove trace limit in issue discovery to annotate all affected traces (#21736, @serena-ruan)
- [Scoring] fix: accept `Sequence` instead of `list` in `to_chat_completions_input` (#21724, @mr-brobot)
- [Tracking] Set `UV_PROJECT_ENVIRONMENT` in `run_uv_sync` to install into the correct Python environment (#21750, @copilot-swe-agent)
- [Tracing / UI] Fix chat UI rendering for OTel GenAI traces with non-standard attributes (#21215, @B-Step62)
- [Build] Fix `build-system` in `examples/uv-dependency-management/pyproject.toml` (#21752, @copilot-swe-agent)
- [Tracing] fix: avoid deepcopy in dataclass JSON serialization in TraceJSONEncoder (#21668, @raulblazquezbullon)
- [Tracing] Support artifact-repo traces in `batch_get_traces` (#21650, @harupy)
- [Evaluation / Tracing] Fall back to agentic judge mode when trace inputs/outputs are missing (#21306, @TomeHirata)
- [UI] Fix chat/session view for LangGraph: deduplicate accumulated messages (#21279, @B-Step62)
- [UI] Show server error detail in Try It panel for budget limit errors (#21568, @TomeHirata)
- [Evaluation] Fix conversation simulator default model encoding on Databricks (#21644, @smoorjani)
- [UI] Delete model definitions when endpoint is deleted from UI (#21649, @TomeHirata)
- [UI] Hide `_issue_discovery_judge` feedback from traces UI (#21648, @harupy)
- [Prompts] Clarify OSS `register_prompt` tag behavior (#21600, @yangbaechu)
- [Prompts / Tracing / UI] Make Prompt column clickable in trace view (#21304, @copilot-swe-agent)
- [UI] Fix dataset link not clickable for external source type (#21342, @smoorjani)
- [Tracing / Tracking] Add audio content normalization for LangChain messages (#21533, @elliotllliu)
- [UI] Add tooltips to display full budget and spend amounts in gateway budgets table (#21573, @copilot-swe-agent)
- [Tracking / UI] downsample rows in SQL, update db index (#20928, @sscheele)
- [Models] Skip `_maybe_save_model` for Databricks ACL-protected artifact URIs (#21602, @mohammadsubhani)
- [UI] Make Try-It UI footer always visible in gateway endpoint modal (#21583, @copilot-swe-agent)
- [Tracing / Tracking] Fix trace assessment filtering and MSSQL pagination syntax errors (#21273, @copilot-swe-agent)
- [Tracing] Fix trace sampling to ensure parent-child consistency (#21524, @harupy)
- [Tracking] Add Azure Government Cloud (usgovcloudapi.net) support to WASBS URI parsing (#21519, @ahringer)
- [Gateway] Change default MLFLOW_GATEWAY_BUDGET_REFRESH_INTERVAL from 60 to 600 seconds (#21565, @copilot-swe-agent)
- [Evaluation / Tracking] Fix scorer re-registration raising RESOURCE_ALREADY_EXISTS in auth layer (#21560, @harupy)
- [Tracking] Harden check when `MLFLOW_ALLOW_PICKLE_DESERIALIZATION` is disabled (#21404, @WeichenXu123)
- [Tracing] Fix trace ID collisions when random seed is set to fixed value (#21418, @WeichenXu123)
- [UI] Remove "Rate Limiting [Coming Soon]" placeholder from gateway UI (#21559, @copilot-swe-agent)
- [Gateway] Remove policy ID from budget limit exceeded error, show budget reset time instead (#21557, @copilot-swe-agent)
- [Evaluation / Tracking] Fix Strands autolog tool input format for `SpanType.TOOL` (#21552, @LeviLong01)
- [Tracing] Fix AttributeError in OpenAI autolog by excluding `run_config` from span attributes (#21454, @MarkVasile)
- [Gateway] Fix singular/plural unit in budget limit exceeded error message (#21538, @copilot-swe-agent)
- [UI] Invalidate budget windows cache on budget policy create/edit/delete (#21535, @copilot-swe-agent)
- [Evaluation] Fix field-based make_judge prompt missing feedback_value_type (#21058, @yangbaechu)
- [Tracing] Set MODEL_PROVIDER across autologging integrations for cost breakdown (#21288, @B-Step62)
- [Evaluation] Fix gateway provider support in third-party judge integrations (ragas, deepeval, phoenix, trulens) (#21414, @copilot-swe-agent)
- [Gateway] Update Anthropic gateway to use GA structured outputs API (#21436, @TomeHirata)
- [Tracking] Adds builtin skops trusted types for LightGBM models (#21412, @WeichenXu123)
- [Tracing / UI] Fix UI flickering in trace review modal during background refetches (#21290, @daniellok-db)
- [Tracking] Add wildcard subdomain support to CORS origins validation (#21468, @arnewouters)
- [UI] Fix refresh button on evaluation runs page to also refresh traces and assessments (#21332, @B-Step62)
- [Models] Fix skops serialization format detection in `_load_pyfunc` (#21480, @copilot-swe-agent)
- [UI] Fix Shift+Enter not creating newlines in assistant chat input (#21341, @smoorjani)
- [UI] Make retrieved document source URLs clickable in span details view (#21340, @smoorjani)
- [Evaluation / Tracing] Fix AttributeError when trace is None in genai evaluation (#19616, @omarfarhoud)
- [Tracking] Fix CrewAI autologging compatibility with crewai >= 1.10 (#21376, @WeichenXu123)
- [Tracing] Remove span name deduplication suffix from TypeScript SDK (#21382, @B-Step62)
- [Evaluation] Fix LLM judge authentication failure when basic-auth is enabled (#21323, @PattaraS)
- [UI] Fix stored XSS via unsafe YAML parsing of MLmodel artifacts (#21435, @harupy)
- [Tracing / UI] Fix Pydantic AI Chat UI rendering for InstrumentedModel LLM spans (#21410, @B-Step62)
- [Models] Fix transformers 5.3.0 compatibility for removed pipeline classes (#21426, @harupy)
- [Tracing / UI] Fix Chat UI not rendering for Google ADK traces (#21274, @B-Step62)
- [Tracking] Fix image artifact filename mangling caused by URL encoding of `%` separator (#21269, @harupy)
- [Tracking] Fix: MLFLOW_ALLOW_PICKLE_DESERIALIZATION=False safety control is ineffective for pyfunc flavor (#21188, @WeichenXu123)
- [Tracing / UI] Fix Pydantic AI autologging: auto-enable instrumentation and fix Chat UI (#21278, @B-Step62)
- [Tracing] Fix span type not translated for OTel spans when MLflow SDK is active (#21307, @B-Step62)
- [UI] Remove redundant "Hide assessments" toggle button (#21378, @B-Step62)
- [Tracking] Fix Mistral autologging compatibility with mistralai >= 2.0 (#21374, @WeichenXu123)
- [Tracking] Fix pydantic-ai autologging compatibility with pydantic-ai >= 1.63.0 (#21373, @WeichenXu123)
- [Tracing / Tracking] Fix Claude Code autologging import collision with local mlflow folders (#21343, @smoorjani)
- [Prompts] Fix stale prompt cache after prompt deletion (#21381, @yangbaechu)
- [Tracing / Tracking] Fix flush_trace_async_logging AttributeError with non-default tracer provider (#21105, @cgrierson-smartsheet)
- [UI] Fix session assessments panel terminology (#21336, @smoorjani)
- [UI] Improve quality chart readability and styling in overview tab (#21325, @B-Step62)
- [Tracing] Support `uv run` in Claude Code tracing hooks (#21327, @copilot-swe-agent)
- [Tracing / UI] Fix Chat tab not rendering for non-OpenAI model names in OpenAI autolog spans (#21356, @TomeHirata)
- [UI] Fix false 'endpoint deleted' warning after endpoint rename (#21333, @TomeHirata)
- [UI] Fix broken image rendering in trace chat collapsed preview (#21291, @harupy)
- [UI] Fix tag key validation UI contradiction (#21140, @KaushalVachhani)
- [Tracing] Use correct `env` key for Claude Code settings environment variables (#21344, @smoorjani)
- [UI] Fix truncated model names in Cost Breakdown donut chart (#21310, @TomeHirata)
- [Evaluation / Tracing] Fix ConversationSimulator validation for predict_fn signatures and context fields (#21171, @yangbaechu)
- [UI] [ML-63097] Fix broken LLM judge documentation links (#21347, @smoorjani)
- [Tracing / Tracking] Add authentication support to OTLP exporter headers (#21230, @giulio-leone)
- [Evaluation / Tracking] Fix deletion of assessments associated with a run (#20624, @retrowhiz)
- [Models] Fix `_deduplicate_requirements` merging marker-differentiated requirements (#21098, @harupy)
- [UI] Fix Tags functionality in Recent Experiments table on Home page (#20907, @joelrobin18)
- [Tracing] Fix MCP fn_wrapper handling of Click UNSET defaults (#20953) (#20962, @yangbaechu)
- [Evaluation] Enable Databricks LLM fallback for available tools extraction (#21017, @xsh310)
- [UI] Fix sorting for timestamp columns in `ExperimentListTable` (#20908, @joelrobin18)
- [UI] Fix tag value input being cleared when entered before key (#20910, @joelrobin18)
- [Docs] Fix LiteLLM model URI format in eval quickstart docs (#20941, @copilot-swe-agent)
- [Tracing] Fix SpanEvent timestamp resolution to use nanoseconds (#20828, @copilot-swe-agent)
- [Tracking] Escape regex special chars in search_experiments LIKE filter (#16667, @joelrobin18)

**Documentation updates**:

- [Docs] docs: clarify `uv` dependency management vs `MLFLOW_LOCK_MODEL_DEPENDENCIES`, add uv workspace limitation (#22312, @copilot-swe-agent)
- [Docs] Document supported provider environment variables for judge models (#22195, @kriscon-db)
- [Docs] Add relative duration examples for uv `--exclude-newer` (#22133, @copilot-swe-agent)
- [Docs] Add secure installs documentation page (#22036, @harupy)
- [Evaluation] Add documentation for issue detection (#22057, @serena-ruan)
- [Tracing] Add OpenHands integration doc (#21933, @B-Step62)
- [Docs / Tracing] Fix `MLFLOW_ENABLE_ASYNC_TRACE_LOGGING` docs to reflect OSS default behavior (#21731, @copilot-swe-agent)
- [Docs] Add note for pickle-free model doc (#21732, @WeichenXu123)
- [Docs] Add experiment note to the pickle-free model format doc page (#21709, @WeichenXu123)
- [Docs] Add Guide: Deploy MLflow to Google Cloud (#21599, @WeichenXu123)
- [Docs] Add Guide: Deploy MLflow to Azure cloud (#21128, @WeichenXu123)
- [Docs / Tracing] Add Goose tracing integration documentation (#21190, @B-Step62)
- [Docs] Expand Koog integration doc (#21218, @B-Step62)
- [Docs / Tracing] Add 'Combine with MLflow SDK' section to OTel integration guides (#21298, @TomeHirata)
- [Docs] docs: add Budget Tracker Strategies guideline to AI Gateway budget page (#21633, @copilot-swe-agent)
- [Docs] Add tracking URI note to mlflow-skinny README (#21638, @harupy)
- [Docs] Add Guide: Deploy MLflow to AWS cloud (#20729, @WeichenXu123)
- [Docs / Models] Deprecate `generate_signature_output` in favor of input_example (#21556, @shivamshinde123)
- [Docs] Claude MCP setup instructions to use `.mcp.json` or CLI (#21609, @copilot-swe-agent)
- [Docs] [1/3] Document OTel attribute mapping (#21478, @B-Step62)
- [Docs] docs: Add OpenAI Responses API examples to gateway passthrough documentation (#21545, @copilot-swe-agent)
- [Docs] Add standalone multimodal content in traces documentation (#21357, @kriscon-db)
- [Docs] Add documentation page for Budget Alerts & Limits (#21121, @TomeHirata)
- [Docs / Models] Add documentation for pickle-free model formats (#20774, @WeichenXu123)
- [Docs / Prompts] Update prompt registry docs to use MLflow 3.x API examples (#21267, @copilot-swe-agent)
- [Docs] docs: Add single quotes to install commands with extras to prevent zsh errors (#21227, @mshavliuk)
- [Docs] Add Amazon Nova bedrock model examples for mlflow.metrics.genai (#21063, @ManasVardhan)
- [Docs] Update SSO oidc plugin doc: add google identity platform / AWS cognito / Azure Entra ID configuration guide (#20591, @WeichenXu123)

**Small bug fixes and documentation updates**:

#22377, #22258, #22260, #22259, #21988, #22000, #21994, #21992, #21991, #21990, #21989, #21986, #21918, #21919, #20739, #21753, #21784, #21785, #21786, #21653, #21647, #21558, #21572, #21567, #21571, #21540, #21544, #21542, #21120, #21114, #21112, #21198, #21111, #21289, #21110, #20743, #21109, #20960, #21125, #21124, #22369, #22261, #22234, #22220 @TomeHirata; #22370, #22277, @xq-yin; #22346, #22311, #22091, #21930, #22235, #22232, #22086, #22008, #21975, #21866, #21940, #21920, #21931, #21820, #21830, #21825, #21810, #21788, #21712, #21620, #21702, #21479, #21495, #21506, #21377, #21010, @B-Step62; #22166, @SomtochiUmeh; #22283, #22083, #22200, #22248, #21317, #22242, #22173, #22239, #22193, #22197, #22224, #22225, #22222, #22138, #22175, #22176, #21932, #22053, #22039, #21860, #21268, #21863, #21833, #21917, #21864, #21804, #21854, #21803, #21840, #21837, #21802, #21831, #21835, #21797, #21821, #21758, #21793, #21747, #21796, #21746, #21718, #21756, #21787, #21745, #21741, #21734, #21719, #21715, #21713, #21716, #21661, #21701, #21407, #21589, #21655, #21703, #21664, #21700, #21663, #21662, #21623, #21622, #21619, #21618, #21546, #21654, #21597, #21625, #21596, #21595, #21594, #21613, #21593, #21592, #21591, #21590, #21588, #21579, #21578, #21577, #21575, #21536, #21531, #21510, #21509, #21492, #21500, #21363, #21499, #21498, #21532, #21497, #21502, #21491, #21361, #21409, #21360, #21408, #21437, #21189, #21187, #21167, #21398, #21209, #21208, #21166, #21207, #21286, #21284, #21367, #21366, #21365, #21206, #21164, #21162, #21297, #21303, #21261, #21090, @serena-ruan; #22179, #22191, #22178, #22007, #22004, #21852, #21799, #21832, #21759, #21717, #21657, #21624, #21541, @kriscon-db; #22374, #21503, #20795, #21372, @WeichenXu123; #22192, #22139, #22136, #22108, #22107, #22104, #22103, #22099, #22094, #22093, #22090, #22087, #22079, #22065, #22064, #22058, #22062, #22051, #22048, #22044, #22035, #22026, #22025, #22021, #21965, #21961, #21959, #21952, #21937, #21936, #21926, #21924, #21916, #21914, #21912, #21911, #21901, #21900, #21897, #21896, #21894, #21891, #21888, #21887, #21885, #21880, #21879, #21878, #21876, #21877, #21875, #21868, #21862, #21861, #21859, #21834, #21808, #21822, #21807, #21766, #21782, #21761, #21757, #21742, #21740, #21737, #21733, #21730, #21729, #21728, #21710, #21694, #21683, #21684, #21677, #21675, #21672, #21671, #21670, #21652, #21651, #21634, #21629, #21627, #21621, #21610, #21543, #21529, #21527, #21523, #21513, #21511, #21508, #21501, #21496, #21486, #21485, #21481, #21477, #21474, #21472, #21471, #21464, #21462, #21457, #21459, #21456, #21455, #21452, #21451, #21449, #21448, #21442, #21441, #21415, #21411, #21402, #21397, #21375, #21369, #21330, #21353, #21335, #21331, #21328, #21285, #21251, #21239, #21235, #21229, #21228, #21224, #21210, #21153, #21147, #21139, #21122, #21113, #21117, #21095, #21091, #21092, #21089, #21088, #21056, #21047, #21044, #21043, #21042, #21040, #21031, #21032, #21024, #21021, #21018, #21011, #21016, #20997, #20994, #20985, #20982, #20981, #20978, #20967, #20966, #20942, #20921, #20916, #20911, #20905, #20909, #20906, #20823, #20820, #20811, #20810, #20788, #20798, #20786, #20754, #20745, #20735, #20724, #20722, #20721, @copilot-swe-agent; #22140, #22180, #22171, #22014, #22009, #22005, #22001, #21921, #21858, #21780, #21640, #21612, #21643, #21563, #21537, #21525, #21275, #21145, #21358, #21272, #21068, #21066, #20789, #21026, #20790, @daniellok-db; #22131, @amotl; #22080, #22056, #22019, #22017, #22018, #22015, #22016, #22013, #22011, #22002, #21996, #21985, #21984, #21981, #21971, #21939, #21838, #21806, #21798, #21748, #21666, #21665, #21642, #21637, #21566, #21539, #21405, #21484, #21439, #21440, #21395, #21195, #21194, #21150, #21029, #21014, #20987, #20738, @harupy; #22115, @sebneira; #21641, #21632, #21614, @dbrx-euirim; #21849, #20939, #20938, #20937, @alkispoly-db; #21846, #21764, #21678, #21644, #21636, #21342, #21430, #21429, #21428, #21446, #21427, #21336, #21339, #21344, #21345, #21033, @smoorjani; #21853, @bbqiu; #21827, @kevin-lyn; #21350, #21777, #21696, #21691, #21515, #21488, #21386, @dbczumar; #21528, #21673, #21549, @debu-sinha; #21658, #21600, #21493, #21393, @yangbaechu; #21660, #21639, #21443, #21444, @PattaraS; #21581, @kennyvoo; #21219, @mprahl; #21424, #21232, #21184, #21178, @danielseong1; #21173, @nananosirova; #20388, @mdalvz0000; #21080, @ManasVardhan

## 3.11.0rc0 (2026-03-16)

We're excited to announce MLflow 3.11.0rc0, which includes several notable updates:

**Major New Features**:

- 🔍 **Automatic Issue Identification**: Automatically identify quality issues in your agent with AI! Use the new "Detect Issues" button in the traces table to analyze selected traces and surface potential problems across categories like correctness, safety, and performance. Issues are linked directly to traces for easy investigation and debugging. (#21431, #21204, #21165, #21163, #21161, @smoorjani, @serena-ruan)
- 💰 **Gateway Budget Alerts & Limits**: Control your AI Gateway spending with configurable budget policies! Set spending limits by time window (daily, weekly, or monthly), receive alerts before hitting limits, and prevent runaway costs with automatic request blocking. The new budget management UI lets you track spending, configure webhooks for notifications, and monitor violations across all your gateway endpoints. (#21116, #21534, #21569, #21473, #21108, @TomeHirata, @copilot-swe-agent)
- 📊 **Trace Graph View**: Visualize complex trace hierarchies with an interactive graph view! Navigate multi-level trace structures, understand parent-child relationships at a glance, and debug complex systems more effectively with a visual representation of your trace topology. (#20607, @joelrobin18)
- 🌐 **Native OpenTelemetry GenAI Convention Support**: MLflow now natively supports the OpenTelemetry GenAI Semantic Conventions for trace export! When exporting traces via OTLP with `MLFLOW_ENABLE_OTEL_GENAI_SEMCONV` enabled, MLflow automatically translates them to follow the OTel GenAI semantic conventions, enabling seamless integration with OTel-compatible observability platforms while preserving GenAI-specific metadata. (#21494, #21495, @B-Step62)
- 🔧 **Opencode Tracing Integration**: Debug smarter with Opencode CLI integration! Track and analyze code execution flows directly from your development workflow, making it easier to identify performance bottlenecks and trace issues back to specific code paths. (#20133, @joelrobin18)
- ⚡ **UV Package Manager Support**: Automatic dependency inference now supports UV! MLflow automatically detects UV projects and captures exact, locked dependencies from your lockfile when logging models, ensuring reproducible environments. (#20344, #20935, @debu-sinha)
- 🔒 **Pickle-Free Model Serialization**: Enhance security with pickle-free model formats! MLflow now supports safer model serialization using torch.export and skops formats, with improved controls when `MLFLOW_ALLOW_PICKLE_DESERIALIZATION=False`. Comprehensive documentation guides you through migrating existing models to pickle-free formats for production deployments. (#21404, #21188, #20774, @WeichenXu123)

**Breaking Changes**:

- ⚠️ **TypeScript SDK Package Renaming**: The MLflow TypeScript SDK packages have been renamed to use npm organization scoping. If you're using the TypeScript SDK, update your `package.json` dependencies and import statements: `mlflow-tracing` → `@mlflow/core`, `mlflow-openai` → `@mlflow/openai`, `mlflow-anthropic` → `@mlflow/anthropic`, `mlflow-gemini` → `@mlflow/gemini`. All packages are now at version `0.2.0`. (#20792, @B-Step62)

Stay tuned for the full release, which will be packed with even more features and bugfixes.

To try out this release candidate, please run:

`pip install mlflow==3.11.0rc0`

## 3.10.1 (2026-03-05)

MLflow 3.10.1 is a patch release that contains some minor feature enhancements, bug fixes, and documentation updates.

Features:

- [UI] Add try-it page on Gateway usage example modal (#21077, @PattaraS)
- [UI] Filter gateway experiments from the experiment list page (#21130, @copilot-swe-agent)

Bug fixes:

- [UI] Fix "View full dashboard" link in gateway usage tab when workspace is enabled (#21191, @copilot-swe-agent)
- [UI] Persist AI Gateway default passphrase security banner dismissal to localStorage (#21292, @copilot-swe-agent)
- [Evaluation] Demote unused parameters log message from WARNING to DEBUG in instructions judge (#21294, @copilot-swe-agent)
- [UI] Clear "All" time selector when switching to overview tab (#21371, @daniellok-db)
- [Prompts / UI] Fix Traces view in Prompts tab not being scrollable (#21282, @TomeHirata)
- [UI] Fix judge builder instruction textarea (#21299, @daniellok-db)
- [UI] Fix group mode to aggregate "Additional runs" as "Unassigned" group in charts (#21155, @copilot-swe-agent)
- [UI] Fix artifact download when workspaces are enabled (#21074, @timsolovev)
- [Tracing] Fix NOT NULL constraint on assessments.trace_id during trace export (#21348, @dbczumar)
- [Tracking] Fix 403 Forbidden for artifact list via query param when `default_permission=NO_PERMISSIONS` (#21220, @copilot-swe-agent)
- [UI] [ML-63097] Fix broken LLM judge documentation links (#21347, @smoorjani)
- [] Fix Run Judge failed with litellm.InternalServerError: Invalid response object. (#21262, @PattaraS)
- [Tracing / UI] Update Action menu: indentation to avoid confusion (#21266, @PattaraS)
- [Model Registry] Fix MlflowClient.copy_model_version for the case that copy UC model across workspaces (#21212, @WeichenXu123)
- [UI] Fix empty description box rendering for sanitized-empty experiment descriptions (#21223, @copilot-swe-agent)
- [Artifacts] Fix single artifact downloading through `HttpArtifactRepository` (#12955, @Koenkk)
- [Tracing] Fix find_last_user_message_index skipping skill content injections (#21119, @alkispoly-db)
- [] Fix retrieval context extraction when span outputs are stored as strings (#21213, @smoorjani)
- [UI] Fix visibility toggle button in chart tooltip not working (#21071, @daniellok-db)
- [UI] Move gateway experiment filtering to server-side query to fix inconsistent page sizes (#21138, @copilot-swe-agent)
- [] Downgrade spurious warning to debug log for gateway endpoints with fallback_config but no FALLBACK models (#21123, @copilot-swe-agent)
- [Tracing] Fix MCP fn_wrapper to pass None for optional params with UNSET defaults (#21051, @yangbaechu)
- [Tracking] Add CASCADE to `logged_model` tables `experiment_id` foreign keys (#20185, @harupy)
- [Tracing] Fix MCP fn_wrapper handling of Click UNSET defaults (#20953) (#20962, @yangbaechu)

Documentation updates:

- [Docs] Update SSO oidc plugin doc: add google identity platform / AWS cognito / Azure Entra ID configuration guide (#20591, @WeichenXu123)
- [Docs / Tracing] Fix distributed tracing rendering and improve doc (#21070, @B-Step62)
- [Docs] docs: Add single quotes to install commands with extras to prevent zsh errors (#21227, @mshavliuk)
- [Docs / Model Registry] Fix outdated docstring claiming models:/ URIs are unsupported in register_model (#21197, @copilot-swe-agent)
- [Docs] Replace MinIO with RustFS in docker-compose setup (#21099, @jmaggesi)

Small bug fixes and documentation updates:

#20740, #21148, #21149, #21096, @TomeHirata; #21368, #21118, @B-Step62; #21384, #21345, #21236, #21106, #21033, #21115, #21034, @smoorjani; #21326, #21133, #21036, @copilot-swe-agent; #21293, @daniellok-db; #21175, @caponetto; #21305, #21264, @serena-ruan; #21216, @justinwei-db; #21038, #21082, @bbqiu; #21143, #20733, @mprahl; #20488, @mdalvz0000; #21142, @EPgg92; #21094, @PattaraS

## 3.10.0 (2026-02-20)

We're excited to announce MLflow 3.10.0, which includes several notable updates:

**Major New Features**:

🏢 **Organization Support in MLflow Tracking Server**: MLflow now supports multi-workspace environments. Users can organize experiments, models, prompts, with a coarser level of unit and logically isolate them in a single tracking server. (#20702, #20657, @mprahl, @Gkrumbach07, @B-Step62)

💬 **Multi-turn Evaluation & Conversation Simulation**: MLflow now supports multi-turn evaluation, including evaluating existing conversations with session-level scorers and simulating conversations to test new versions of your agent, without the toil of regenerating conversations. Use the session-level scorers introduced in MLflow 3.8.0 and the brand new session UIs to evaluate the quality of your conversational agents and enable automatic scoring to monitor quality as traces are ingested. (#20243, #20377, #20289, @smoorjani)

💰 **Trace Cost Tracking**: Gain visibility into your LLM spending! MLflow now automatically extracts model information from LLM spans and calculates costs, with a new UI that renders model and cost data directly in your trace views. (#20327, #20330, @serena-ruan)

🎯 **Navigation bar redesign**: We've redesigned the navigation to provide a frictionless experience. A new workflow type selector in the top-level navbar lets you quickly switch between GenAI and Classical ML contexts, with streamlined sidebars that reduce visual clutter. (#20158, #20160, #20161, #20699, @ispoljari, @daniellok-db)

🎮 **MLflow Demo Experiment**: New to MLflow GenAI? With one click, launch a pre-populated demo and explore tracing, evaluation, and prompt management in action. No configuration, no code required. (#19994, #19995, #20046, #20047, #20048, #20162, @BenWilson2)

📊 **Gateway Usage Tracking**: Monitor your AI Gateway endpoints with detailed usage analytics. A new usage page shows request patterns and metrics, with trace ingestion that links gateway calls back to your experiments for end-to-end observability. (#20357, #20358, #20642, @TomeHirata)

⚡ **In-UI Trace Evaluation**: Users can now run custom or pre-built LLM judges directly from the traces and sessions UI. This enables quick evaluation of individual traces and individual without context switching to the python SDK. (#20360, @hubertzub-db, @danielseong1)

Features:

- [UI] Add sliding animation to workflow switch component (#20831, @daniellok-db)
- [Tracing] Display cached tokens in trace UI (#20957, @TomeHirata)
- [Evaluation] Move select traces button to be next to Run judge (#20992, @PattaraS)
- [Gateway] Distributed tracing for gateway endpoints (#20864, @TomeHirata)
- [Gateway] Add user selector in the gateway usage page (#20944, @TomeHirata)
- [Docs] [MLflow Demo] Docs for GenAI Demo (#20240, @BenWilson2)
- [UI] Move Getting Started above experiments list and make collapsible (#20691, @B-Step62)
- [Model Registry / Tracking] Add mlflow `migrate-filestore` command (#20615, @harupy)
- [UI] Add visual indicator for demo experiment in experiment list (#20787, @B-Step62)
- [Scoring] Enable parquet content_type in the scoring server input for pyfunc (#20630, @TFK1410)
- [UI] feat(ui): Add workspace landing page, multi-workspace support, and qu… (#20702, @Gkrumbach07)
- [Tracking] Merge workspace feature branch into master (#20657, @B-Step62)
- [Gateway] Add Gateway Usage Page (#20642, @TomeHirata)
- [Gateway] Add usage section in endpoint page (#20357, @TomeHirata)
- [UI] [ MLflow Demo ] UI updates for MLflow Demo interfaces (#20162, @BenWilson2)
- [Build] Support comma-separated rules in `# clint: disable=` comments (#20651, @copilot-swe-agent)
- [Build / Docs / Models / Projects / Scoring] Replace `virtualenv` with `python -m venv` in virtualenv env_manager path (#20640, @copilot-swe-agent)
- [Tracing] Add per-decorator `sampling_ratio_override` parameter to `@mlflow.trace` (#19784, @harupy)
- [Evaluation / Tracking] Add `mlflow datasets list` CLI command (#20167, @alkispoly-db)
- [Gateway] Add trace ingestion for Gateway endpoints (#20358, @TomeHirata)
- [Tracing] feat(typescript-anthropic): add streaming support (#20384, @rollyjoel)
- [Evaluation] Add delete dataset records API (#19690, @joelrobin18)
- [UI] Add tooltip link to navigate to traces tab with time range filter (#20466, @serena-ruan)
- [Tracking] [MLflow Demo] Add mlflow demo cli command (#20048, @BenWilson2)
- [Evaluation] Add an SDK for distillation from conversation to goal/persona (#20289, @smoorjani)
- [Tracing] Livekit Agents Integration in MLflow (#20439, @joelrobin18)
- [Tracing / UI] Enable running scorers/judges from trace details drawer in UI (#20518, @danielseong1)
- [Gateway] link gateway and experiment (#20356, @TomeHirata)
- [Prompts] Add optimization backend APIs to auth control (#20392, @chenmoneygithub)
- [Tracing] Add an SDK for search sessions to get complete sessions (#20288, @smoorjani)
- [Tracing] Reasoning in Chat UI Mistral + Chat UI (#19636, @joelrobin18)
- [Evaluation] Add TruLens third-party scorer integration (#19492, @debu-sinha)
- [Evaluation / Tracing] Add Guardrails AI scorer integration (#20038, @debu-sinha)
- [Tracking] [MLflow Demo] Add Prompt demo data (#20047, @BenWilson2)
- [Tracking] [MLflow Demo] Add Eval simulation data (#20046, @BenWilson2)
- [Tracking] [MLflow Demo] Add trace data for demo (#19995, @BenWilson2)
- [Tracking] Support get_dataset(name=...) in OSS environments (#20423, @alkispoly-db)
- [UI] Add session comparison UI with goal/persona matching (#20377, @smoorjani)
- [UI] Model and cost rendering for spans (#20330, @serena-ruan)
- [UI] [1/x] Support span model extraction and cost calculation (#20327, @serena-ruan)
- [Evaluation] Make conversation simulator public and easily subclassable (#20243, @smoorjani)
- [Prompts] Add progress tracking for prompt optimization job (#20374, @chenmoneygithub)
- [Prompts] Prompt Optimization backend PR 3: Add Get, Search, and Delete prompt optimization job APIs (#20197, @chenmoneygithub)
- [Prompts] Track intermediate candidates and evaluation scores in gepa optimizer (#20198, @chenmoneygithub)
- [Tracking] [MLflow Demo] Base implementation for demo framework (#19994, @BenWilson2)
- [Prompts] Prompt Optimization backend PR 2: Add CreatePromptOptimizationJob and CancelPromptOptimizationJob (#20115, @chenmoneygithub)
- [Tracing] Support shift+select for Traces (#20125, @B-Step62)
- [UI] Ml61127/remove experiment type selector inside experiment page (#20161, @ispoljari)
- [UI] Ml61126/remove nested sidebars within gateway and experiments tab (#20160, @ispoljari)
- [UI] [ML-61124]: add selector for workflow type in top level navbar (#20158, @ispoljari)
- [Prompts / UI] Feat/render md in prompt registry (#19615, @iyashk)
- [Prompts] [Prompt Optimization Backend PR #1] Wrap prompt optimize in mlflow job (#20001, @chenmoneygithub)
- [Tracking] Add --experiment-name option to mlflow experiments get command (#19929, @alkispoly-db)

Bug fixes:

- [Tracing / UI] Fix infinite fetch loop in trace detail view when num_spans metadata mismatches (#20596, @coldzero94)
- [UI] fix:implement dark mode in experiment correctly (#20974, @intelliking)
- [Evaluation] Fix 'Select traces' do not show new traces in Judge UI (#20991, @PattaraS)
- [Tracing / Tracking] Fix RecursionError in strands, semantic_kernel, and haystack autologgers with shared tracer provider (#20809, @cgrierson-smartsheet)
- [Tracking] fix(tracking): Fix IntegrityError in log_batch when duplicate metrics span multiple key batches (#20807, @aws-khatria)
- [Tracing] Support native tool calls in CrewAI 1.9.0+ autolog tests (#20742, @TomeHirata)
- [Evaluation] Fix retrieval_relevance assessments logged to wrong span with missing chunk index (#20998, @smoorjani)
- [Evaluation] Fix missing session metadata on failed session-level scorer assessments (#20988, @smoorjani)
- [Tracking] Enhance path validation in check_tarfile_security for windows (#20924, @TomeHirata)
- [Docs] Fix admonition link underlines not rendering (#20990, @copilot-swe-agent)
- [Tracking] Rebuild `SearchTraces` V2 request body on `ENDPOINT_NOT_FOUND` fallback (#20963, @brendanmaguire)
- [Build] Add model version search filtering based on user permissions (#20964, @TomeHirata)
- [Tracing] Display notebook trace viewer when workspace is on (#20947, @TomeHirata)
- [Tracing] Add `MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE` flag to prevent local file inclusion in API gateway (#20965, @TomeHirata)
- [Tracking] Fix Claude Agent SDK tracing by capturing messages from receive_messages (#20778, @smoorjani)
- [Build / Tracking] Add missing authentication for fastapi routes (#20920, @TomeHirata)
- [Evaluation] Fix guardrails scorer compatibility with guardrails-ai 0.9.0 (#20934, @smoorjani)
- [UI] Fix duplicated title and add icons to Experiments/Prompts page headers (#20813, @B-Step62)
- [Tracing] Trace UI papercut: highlight searched text and change search box hint's wording. (#20841, @PattaraS)
- [Prompts] Fix arbitrary file read via prompt tag validation bypass in Model Registry (#20833, @TomeHirata)
- [Tracking] Fix `RestException` crash on null `error_code` and incorrect except clause (#20903, @copilot-swe-agent)
- [UI] Fix Disable action button in Traces Tab (#20883, @joelrobin18)
- [UI] Fix experiment rename modal not refreshing experiment details (#20882, @joelrobin18)
- [Build] Skip workspace header when workspace is disabled (#20904, @TomeHirata)
- [UI] Block CORS for ajax paths (#20832, @TomeHirata)
- [UI] [UI] Improve empty states across Experiments, Models, Prompts, and Gateway pages (#20044, @ridgupta26)
- [UI] UI: Improve empty states for Traces and Sessions tabs (#20034, @ridgupta26)
- [Build] Validate webhook url to fix SSRF vulnerability (#20747, @TomeHirata)
- [Scoring / Tracing] Fix TypeError in online scoring config endpoint when basic-auth is enabled (#20783, @copilot-swe-agent)
- [Tracing] Fix `experiment_id` type error in gateway config resolver (#20764, @copilot-swe-agent)
- [UI] Fix docs link to respect workflow type (GenAI vs ML) (#20752, @copilot-swe-agent)
- [Tracking] Fix: Do not emit pickle warning when user calls `mlflow.pyfunc.log_model` with `loader_module` param (#20727, @WeichenXu123)
- [Tracing] Change cache config to prevent search bounce (#20688, @PattaraS)
- [Evaluation] Fix multiple align() calls on MemoryAugmentedJudge (#20708, @smoorjani)
- [Evaluation] Batch embedding calls for Databricks endpoints to avoid size limit errors (#20685, @smoorjani)
- [Evaluation] Fix the UI for MemAlign-ed scorers (#20632, @smoorjani)
- [Tracing] Fix type hints lost with @mlflow.trace decorator (#20648, @veeceey)
- [Evaluation] Use JSONAdapter for best-effort structured outputs in MemAlign predictions (#20679, @smoorjani)
- [Tracking] Fix `mlflow demo` URL to use experiment ID instead of name (#20678, @copilot-swe-agent)
- [Tracking] Fix circular import in FileStore caused by PromptVersion import (#20677, @copilot-swe-agent)
- [Scoring / Tracing] Fix error handling for streaming request (#20610, @TomeHirata)
- [Models] Fix warning message: add space and documentation link for pickle security (#20656, @copilot-swe-agent)
- [Evaluation] Fix SHAP compatibility for shap >= 0.47 (#20623, @copilot-swe-agent)
- [Prompts] Fix the deadlock between run linking and trace linking (#20620, @TomeHirata)
- [Tracking] Fix FTP artifact path handling on Windows with Python 3.11+ (#20622, @copilot-swe-agent)
- [Evaluation] Fix failed judge call error propagation (#20601, @AveshCSingh)
- [Tracking] Fix off-by-one error in `_validate_max_retries` and `_validate_backoff_factor` (#20597, @vb-dbrks)
- [Prompts] Fix bug: linking prompt to experiments does not work for default experiments (#20588, @PattaraS)
- [Build] Fix Docker full image tags not being published for versioned releases (#20589, @copilot-swe-agent)
- [Prompts] Implement locking mechanism to prevent race conditions during prompt linking (#20586, @TomeHirata)
- [Prompts] Revert "Fix bug: linking prompt to experiments does not work for defa… (#20585, @PattaraS)
- [Prompts] Fix bug: linking prompt to experiments does not work for default experiments (#20562, @PattaraS)
- [Model Registry] Fix N+1 query issue in search_registered_models (#20493, @Karim-siala)
- [Tracking] Fix optimistic pagination in SQLAlchemy store `_search_runs` and handle `max_results=None` (#20547, @copilot-swe-agent)
- [UI] Add cancel button for LLM judge evaluations in trace details drawer (#20519, @danielseong1)
- [UI] Fix incorrect 'Trace level' label in session judges modal (#20520, @danielseong1)
- [Tracing] fix: allow overriding notebook trace iframe base URL (#20485, @TatsuyaHayashino)
- [Prompts] Include the prompt model config in the optimized prompt (#20431, @chenmoneygithub)
- [Tracing / UI] Fix Anthropic trace UI rendering for tool_result with image content (#20190, @joncarter1)
- [Tracking] Enforce authorization on AJAX proxy artifact APIs (#20035, @mprahl)
- [Tracking] Ensure server-provided artifact root is reused on MLflowClient calls (#19336, @mprahl)
- [UI] Fix trace selection not registering in SelectTracesModal (#20099, @joelrobin18)

Documentation updates:

- [Docs] Add documentation for `mlflow migrate-filestore` command (#20616, @harupy)
- [Docs] Document X-MLFLOW-WORKSPACE header for AI Gateway endpoints with workspace fallback behavior (#20984, @copilot-swe-agent)
- [Docs] Fix outdated server-features references to server-info (#20948, @copilot-swe-agent)
- [Docs / Tracing] Remove span attributes filtering from search traces documentation (#20858, @copilot-swe-agent)
- [Docs] Add Modal as a supported deployment target with full documentation (#20032, @debu-sinha)
- [Docs] Add gateway usage tracking doc page (#20748, @TomeHirata)
- [Docs / Evaluation] Fix MemAlign bug bash issues (#20712, @veronicalyu320)
- [Docs] Fix docs: trace spans are stored in database, not artifact storage (#20668, @B-Step62)
- [Prompts] Change header level for "Automatic Prompt Linking" section in `use-prompts-in-apps.mdx` (#20661, @PattaraS)
- [Docs] Multi-turn evaluation launch documentation (#20443, @smoorjani)
- [Prompts] Update `use-prompts-in-apps.mdx` with a section for prompt linking under traced method (#20593, @PattaraS)
- [Docs] docs: Add missing targets arg in huggingface dataset docs (#20637, @KarelZe)
- [Build] Display rule names instead of IDs in clint error output (#20592, @copilot-swe-agent)
- [Docs] Detailed guide for setting up SSO with mlflow-oidc-auth plugin (#20556, @WeichenXu123)
- [Prompts] Mark prompt registry APIs as stable. (#20507, @PattaraS)
- [Docs] code-based scorer examples (#20407, @SomtochiUmeh)
- [Docs] Custom judges section (#20393, @SomtochiUmeh)
- [Docs] (mostly) copy over eval datasets article from managed docs (#19787, @achen530)
- [Docs] Add the RAG built-in judges section (#20369, @SomtochiUmeh)
- [Docs] Fix `ToolAgent` name formatting in ag2 documentation and examples (#20470, @Umakanth555)
- [Docs] Add collection_name parameter to CrewAI knowledge configuration in docs and example (#20469, @Umakanth555)
- [Docs] Update index and predefined judges pages (#20368, @SomtochiUmeh)
- [Docs] docs: Clarify -full Docker image availability from v3.9.0 onwards (#20223, @copilot-swe-agent)
- [Docs] Generalize Knowledge Cutoff Note in CLAUDE.md beyond model names (#20165, @copilot-swe-agent)

Small bug fixes and documentation updates:

#20959, #20915, #20986, #20956, #20912, #20955, #20943, #20919, #20776, #20826, #20781, #20767, #20761, #20760, #20763, #20762, #20687, #20746, #20682, #20667, #20658, #20578, #20559, #20495, #20497, @TomeHirata; #21006, #20980, #20707, #20777, @bbqiu; #20950, #21008, #20877, #20822, #20817, #20813, #20816, #20796, #20815, #20765, #20716, #20689, #20744, #20690, #20451, #20502, #20252, #20314, #20210, @B-Step62; #21000, #20975, #20806, #20449, #20686, #20603, #20573, #20572, #20584, #20551, #20526, #20550, #20523, #20525, #20453, #20478, #20452, #20438, #20474, #20460, #20457, #20459, #20456, #20444, #20418, #20285, #20284, #20283, #20282, #20281, #20280, #20051, @smoorjani; #21005, #21007, #20880, #20857, #20802, #20779, #20717, #20713, #20714, #20692, #20693, #20683, #20675, #20665, #20674, #20673, #20663, #20662, #20659, #20652, #20649, #20650, #20647, #20646, #20641, #20638, #20635, #20634, #20633, #20626, #20625, #20621, #20619, #20618, #20617, #20606, #20564, #20581, #20570, #20568, #20566, #20558, #20560, #20543, #20554, #20537, #20536, #20532, #20530, #20528, #20512, #20505, #20501, #20498, #20496, #20491, #20490, #20489, #20487, #20486, #20484, #20483, #20482, #20441, #20436, #20427, #20417, #20400, #20399, #20397, #20395, #20396, #20391, #20342, #20341, #20332, #20326, #20316, #20315, #20305, #20300, #20299, #20297, #20293, #20268, #20262, #20260, #20251, #20250, #20244, #20235, #20228, #20227, #20226, #20220, #20202, #20186, #20172, #20152, #20150, #19984, #20102, #20098, #20095, #20093, #20094, #20091, #20090, #20089, #20088, #20087, #20086, #20085, #20084, #20083, #20082, #20081, #20080, #20077, #20076, #20075, #20070, #20067, #20069, #20020, #20026, @copilot-swe-agent; #20793, #20791, #20768, @WeichenXu123; #20979, #20701, #20609, #20608, #20569, #20535, #20481, #20318, #20224, #20149, #20119, #20068, #20014, #20016, #20019, @harupy; #20973, @Gkrumbach07; #21003, #20936, #20730, #20041, #20381, @xsh310; #20989, #20830, #20766, #20759, #20758, #20757, #20756, #20699, #20697, #20696, #20695, #20694, #20255, #20254, #20253, #20248, #20247, #20010, #20009, #19999, #19998, #19976, #19975, #19974, #19973, #19971, @daniellok-db; #20976, @aravind-segu; #20725, #20339, #20565, #20660, #20455, #20440, #20404, #20403, #20402, #20567, #20542, #20541, #20540, #20557, #20503, #20506, #20500, #20499, #20467, #20338, #20337, #20331, #20462, #20329, #20328, #20323, @serena-ruan; #20737, @jamesbxwu; #20862, #20861, @PattaraS; #20805, #20705, #20373, @mprahl; #20773, @etirelli; #20753, @etscript; #20629, #19758, @justinwei-db; #20711, @kevin-lyn; #20576, @nisha2003; #20553, #20521, @danielseong1; #20548, @bartosz-grabowski; #20504, @smivv; #20527, @BenWilson2; #20363, #20364, @rollyjoel; #20494, @dbczumar; #20360, #20340, #20313, #20312, #20276, #20275, #20261, #20233, #19484, @hubertzub-db; #20359, @LiberiFatali; #20386, @chenmoneygithub; #20159, @ispoljari

## 3.10.0rc0 (2026-02-11)

We're excited to announce MLflow 3.10.0rc0, which includes several notable updates:

**Major New Features**:

- 🏢 **Organization Support in MLflow Tracking Server**: MLflow now supports multi-workspace environments! You can organize your experiments and resources across different workspaces with a new landing page that lets you navigate between them seamlessly. (#20702, #20657, @Gkrumbach07, @B-Step62)
- 💬 **Multi-turn Conversation Simulation**: Building on the conversation simulator introduced in 3.9, we've made it fully public and easily subclassable. You can now create custom simulation scenarios, compare sessions with goal/persona matching, and distill conversations into reusable goal/persona pairs for comprehensive agent testing. (#20243, #20377, #20289, @smoorjani)
- 💰 **Trace Cost Tracking**: Gain visibility into your LLM spending! MLflow now automatically extracts model information from LLM spans and calculates costs, with a new UI that renders model and cost data directly in your trace views. (#20327, #20330, @serena-ruan)
- 🎯 **Top-level GenAI/Classical ML Split**: We've redesigned the navigation to provide a frictionless experience. A new workflow type selector in the top-level navbar lets you quickly switch between GenAI and Classical ML contexts, with streamlined sidebars that reduce visual clutter. (#20158, #20160, #20161, #20699, @ispoljari, @daniellok-db)
- 🎮 **MLflow Demo Experiment**: Get started with MLflow faster than ever! The new `mlflow demo` CLI command generates a fully-populated demo environment with sample traces, prompts, and evaluation data so you can explore MLflow's features hands-on without any setup. (#19994, #19995, #20046, #20047, #20048, #20162, @BenWilson2)
- 📊 **Gateway Usage Tracking**: Monitor your AI Gateway endpoints with detailed usage analytics. A new usage page shows request patterns and metrics, with trace ingestion that links gateway calls back to your experiments for end-to-end observability. (#20357, #20358, #20642, @TomeHirata)

Stay tuned for the full release, which will be packed with even more features and bugfixes.

To try out this release candidate, please run:

`pip install mlflow==3.10.0rc0`

## 3.9.0 (2026-01-28)

We're excited to announce MLflow 3.9.0, which includes several notable updates:

**Major New Features**:

- 🔮 **MLflow Assistant**: Figuring out the next steps to debug your apps and agents can be challenging. We're excited to introduce the MLflow Assistant, an in-product chatbot that can help you identify, diagnose, and fix issues. The assistant is backed by Claude Code, and directly passes context from the MLflow UI to Claude. Click on the floating "Assistant" button in the bottom right of the MLflow UI to get started!
- 📈 **Trace Overview Dashboard**: You can now get insights into your agent's performance at a glance with the new "Overview" tab in GenAI experiments. Many pre-built statistics are available out of the box, including performance metrics (e.g. latency, request count), quality metrics (based on assessments), and tool call summaries. If there are any additional charts you'd like to see, please feel free to raise an issue in the MLflow repository!
- ✨ **AI Gateway**: We're revamping our AI Gateway feature! AI Gateway provides a unified interface for your API requests, allowing you to route queries to your LLM provider(s) of choice. In MLflow 3.9.0, the Gateway server is now located directly in the tracking server, so you don't need to spin up a new process. Additional features such as passthrough endpoints, traffic splits, and fallback models are also available, with more to come soon! For more detailed information, please take a look at the [docs](https://mlflow.org/docs/latest/genai/governance/ai-gateway/).
- 🔎 **Online Monitoring with LLM Judges**: Configure LLM judges to automatically run on your traces, without having to write a line of code! You can either use one of our [pre-defined judges](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/predefined/), or provide your own prompt and instructions to create custom metrics. Head to the new "Judges" tab within the GenAI Experiment UI to get started.
- 🤖 **Judge Builder UI**: Define and iterate on custom LLM judge prompts directly from the UI! Within the new "Judges" tab, you can create your own prompt for an LLM judge, and test-run it on your traces to see what the output would be. Once you're happy with it, you can either use it for online monitoring (as mentioned above), or use it via the Python SDK for your evals.
- 🔗 **Distributed Tracing**: Trace context can now be propagated across different services and processes, allowing you to truly track request lifecycles from end to end. The related APIs are defined in the `mlflow.tracing.distributed` module (with more documentation to come soon).
- 📚 **MemAlign - a new judge optimizer algorithm**: We're excited to introduce `MemAlignOptimizer`, a new algorithm that makes your judges smarter over time. It learns general guidelines from past feedback while dynamically retrieving relevant examples at runtime, giving you more accurate evaluations.

Features:

- [Gateway] Add LiteLLM provider to support many other providers (#19394, @TomeHirata)
- [Gateway] Add passthrough support for Anthropic Messages API (#19423, @TomeHirata)
- [Gateway] Add passthrough support for Gemini `generateContent` and `streamGenerateContent` APIs (#19425, @TomeHirata)
- [Gateway] Add routing strategy and fallback configuration support for gateway endpoints (#19483, @TomeHirata)
- [Gateway] Deprecate Unity Catalog function integration in AI Gateway (#19457, @harupy)
- [Gateway / UI] Create List API Keys landing page (#19441, @BenWilson2)
- [Gateway / UI] Add Create API Keys functionality (#19442, @BenWilson2)
- [Gateway / UI] Add delete and update capabilities for API Keys (#19446, @BenWilson2)
- [Gateway / UI] Add endpoint listing page and tab layout (#19474, @BenWilson2)
- [Gateway / UI] Add Create endpoint page and enhance provider select (#19475, @BenWilson2)
- [Gateway / UI] Add Model select functionality for endpoint creation (#19477, @BenWilson2)
- [Gateway / UI] Add Auth config to endpoint creation (#19494, @BenWilson2)
- [Gateway / UI] Add the Endpoint Edit Page (#19502, @BenWilson2)
- [Gateway / UI] Refactor the provider display for better UX (#19503, @BenWilson2)
- [Gateway / UI] Create Endpoint details page (#19537, @BenWilson2)
- [Gateway / UI] Add security notice banner (#19538, @BenWilson2)
- [Gateway / UI] Create common editable combo box with extra modal select (#19546, @BenWilson2)
- [Evaluation] Introduce `MemAlign` as a new optimizer for judge alignment (#19598, @smoorjani)
- [Evaluation] Parallelize LLM calls in `MemAlign` guideline distillation (#20291, @veronicalyu320)
- [Evaluation] Add `GePaAlignmentOptimizer` for judge instruction optimization (#19882, @alkispoly-db)
- [Evaluation] Add `Fluency` scorer for evaluating text quality (#19414, @alkispoly-db)
- [Evaluation] Add `KnowledgeRetention` built-in scorer (#19436, @alkispoly-db)
- [Evaluation] Implement automatic discovery for builtin scorers (#19443, @alkispoly-db)
- [Evaluation] Add Phoenix (Arize) third-party scorer integration (#19473, @debu-sinha)
- [Evaluation] Add gateway provider support for scorers (#19470, @danielseong1)
- [Evaluation] Introduce a conversation simulator into `mlflow.genai` (#19614, @smoorjani)
- [Evaluation] Integrate conversation simulation into `mlflow.genai.evaluate` (#19760, @smoorjani)
- [Evaluation] Make conversation simulator work with datasets (#19845, @SomtochiUmeh)
- [Evaluation] Support for conversational datasets with persona, goal, and context (#19686, @SomtochiUmeh)
- [Evaluation] Introduce conversational guidelines scorer (#19729, @smoorjani)
- [Evaluation] Update tool call correctness judge to accept expected tool calls (#19613, @smoorjani)
- [Evaluation] Support trace parsing fallback using Databricks model (#19654, @AveshCSingh)
- [Evaluation] Documentation for online evaluation / scoring (#20103, @dbczumar)
- [Evaluation] Job backend: Update job backend to use static names rather than function full names (#19430, @WeichenXu123)
- [Evaluation] Job backend: support job cancellation (#19565, @WeichenXu123)
- [Tracing] Support distributed tracing (#19920, @WeichenXu123)
- [Tracing] Trace Metrics backend (#19271, @serena-ruan)
- [Tracing] Add `IS NULL` / `IS NOT NULL` comparator support for trace metadata filtering (#19720, @dbczumar)
- [Tracing] Auto-navigate to Events tab when clicking error spans (#20188, @anshuman-sahu)
- [Tracing] Support shift+select for Traces (#20125, @B-Step62)
- [Tracing] SpringAI Integration (#19949, @joelrobin18)
- [Tracing] Reasoning in Chat UI for OpenAI, Anthropic, Gemini, Langchain, and PydanticAI (#19535, #19541, #19627, #19651, #19657, @joelrobin18)
- [UI] Merge MLflow Assistant branch (#20011, @B-Step62)
- [UI] Current Page context to assistant (#20139, @joelrobin18)
- [UI] Assistant regenerate button (#20066, @joelrobin18)
- [UI] Copy button Assistant (#20063, @joelrobin18)
- [UI] Overview tab for GenAI experiments (#19521, @serena-ruan)
- [UI] Enable Scorers UI feature flags (#19842, @danielseong1)
- [UI] Improve LLM judge creation modal UX and variable ordering (#19963, @danielseong1)
- [UI] Hide instructions section for built-in LLM judges (#19883, @danielseong1)
- [UI] Change model provider and name to dropdown list (#19653, @chenmoneygithub)
- [Prompts] Support Jinja2 template in prompt registry (#19772, @B-Step62)
- [Prompts] Support metaprompting in `mlflow.genai.optimize_prompts()` (#19762, @chenmoneygithub)
- [Prompts] Add option to delegate saving dspy model to `dspy.module.save` API (#19704, @WeichenXu123)
- [Prompts / UI] Add traces mode to prompts details page and implement filtered traces (#19599, @TomeHirata)
- [Tracking] Support `mlflow.genai.to_predict_fn` for app invocation endpoints (#19779, @jennsun)
- [Tracking] Add `log_stream` API for logging binary streams as artifacts (#19104, @harupy)
- [Tracking] Add `import_checkpoints` API for databricks SGC Checkpointing with MLflow (#19839, @WeichenXu123)
- [Tracking] Support GC clean up for Historical Jobs (#19626, @joelrobin18)
- [Tracking] Add `JupyterNotebookRunContext` for Tracking local Jupyter notebook as the source (#19162, @iyashk)
- [Tracking] Full docker image support with db (#19979, @serena-ruan)
- [Tracking] Add react route handling to communicate with the tracking server (#19010, @BenWilson2)
- [Tracking] [TypeScript SDK] Simplify Databricks auth by delegating to Databricks SDK (#19434, @simonfaltum)
- [Models] Safe model serialization: Support saving pytorch model via `torch.export.save`, add `skops` serialization format, and deprecate unsafe pickle/cloudpickle formats (#18759, #18832, #19692, #20151, @WeichenXu123)

Bug fixes:

- [Gateway] Fix Anthropic and Gemini streaming for LiteLLM providers (#20398, @TomeHirata)
- [Build] Include git submodule contents in Python package build (#20394, @copilot-swe-agent)
- [Tracing] Fix duplicate traces in semantic kernel autolog (#20206, @harupy)
- [Tracing] Fix Claude autolog to prioritize settings.json over OS environment variables (#20376, @alkispoly-db)
- [Evaluation] Fix temperature/json issues with `ConversationSimulator` on managed (#20236, @xsh310)
- [Tracing / UI] Add support for OpenAI function calling inputs in chat UI parsing (#20058, @daniellok-db)
- [Tracking] Update checking code for pickle deserialization (#20267, @WeichenXu123)
- [Gateway] Fix Vertex AI model configuration (#20242, @TomeHirata)
- [UI] Store gateway<>scorer binding correctly (#20176, @TomeHirata)
- [Evaluation] Support `SparkDF` trace handling in eval (#20207, @BenWilson2)
- [Evaluation] Fix tool name extraction for tool call correctness (#20201, @smoorjani)
- [Prompts] Fix scorers issue in metaprompting (#20173, @chenmoneygithub)
- [UI] Propagate Run id context to Assistant (#20138, @joelrobin18)
- [Model Registry] Allow for model registration to use KMS auth from different workspace (#20156, @BenWilson2)
- [UI] Improve scorer trace picker UX and validation (#20178, @danielseong1)
- [Evaluation] Improve `MemAlign` optimizer for incremental judge alignment (#20049, @veronicalyu320)
- [Evaluation] Fix bug with max tokens using max output tokens (#20174, @smoorjani)
- [Evaluation] Fix a race condition bug when using DF inputs for genai eval (#20079, @BenWilson2)
- [Tracking] Fix `DATABRICKS_CONFIG_PROFILE` env var detection when fetching databricks credentials (#20112, @daniellok-db)
- [Gateway] Move gateway invocation validation to fastapi middleware (#20111, @TomeHirata)
- [Prompts] Fix the length check in `mlflow.genai.optimize_prompts()` (#19993, @chenmoneygithub)
- [UI] Fix trace selection not registering in SelectTracesModal (#20099, @joelrobin18)
- [UI] Fix LimitOverrunError in Assistant streaming (#20078, @joelrobin18)
- [Tracing] CC Token usage (#20022, @joelrobin18)
- [Gateway] Remove MLflow-specific `auth_mode` from `LiteLLMConfig` (#20059, @TomeHirata)
- [UI] Assistant UI fix for dark theme (#20056, @joelrobin18)
- [Tracing] Isolate runtime context between opentelemetry and mlflow (#19797, @B-Step62)
- [UI] Prevent spurious 404 requests for relative image URLs in markdown (#20003, @harupy)
- [Tracing] Support MLflow tracing with OpenTelemetry auto-instrumentation (#19501, @serena-ruan)
- [UI] [UI] Fix session selector table column resizing and link behavior (#19927, @danielseong1)
- [Gateway] Add Azure provider support in gateway configuration (#19933, @TomeHirata)
- [Gateway] Propagate extra auth config to LiteLLM provider (#19931, @TomeHirata)
- [Evaluation / UI] Add missing retrieval context error for retrieval scorers (#19895, @danielseong1)
- [Evaluation / UI] Improve trace selection UX in scorer/judge UI (#19913, @danielseong1)
- [Model Registry / Models] Fix `infer_code_paths` to capture transitive imports of functions/classes (#19814, @copilot-swe-agent)
- [Tracking] fix for addressing rest api call latency in databricks job run (#19886, @WeichenXu123)
- [UI] Enable {{trace}} variable support in sample judge evaluation (#19851, @danielseong1)
- [Scoring] Check security before extracting tar file (#19557, @WeichenXu123)
- [Gateway] Fix authorization header duplication (#19853, @TomeHirata)
- [Gateway] Fix Gateway error handling to translate `MlflowException` to `HTTPException` (#19728, @danielseong1)
- [Gateway] Remove `gateway_deprecated` decorator - AI Gateway is not deprecated (#19821, @copilot-swe-agent)
- [Tracking] Make local artifact location creation lazy to support read-only proxy environments (#19678, @BenWilson2)
- [Evaluation] fixed databricks hosted llm failure due to `response_schema` injection (#19741, @sinanshamsudheen)
- [Evaluation] Add `@overload` annotations to `@scorer` decorator for proper type inference (#19570, @mr-brobot)
- [Tracking] Add debug logging for 500 errors in `catch_mlflow_exception` (#19781, @harupy)
- [Tracing] [Bug fix] Support search traces by string feedback / expectation values (#19719, @dbczumar)
- [Tracing / UI] Fix scorer creation UX issues (#19756, @danielseong1)
- [Evaluation] Fix `KnowledgeRetention` model parameter not propagating to inner scorer (#19753, @danielseong1)
- [Tracking] [BUG] `serve-artifacts` is not enabled in docker-compose #19700 (#19701, @zjffdu)
- [Tracing] Fix type signature loss in `@trace_disabled` decorator (#19569, @mr-brobot)
- [Tracking] Fix: Return 400 instead of 500 for invalid experiment_id (#19655, @copilot-swe-agent)
- [Models] Fix schema enforcement for pandas `StringDtype` (#19518, @harupy)
- [Tracing] Fix Python 3.12 `DeprecationWarning` from `generator.throw()` in tracing (#19629, @mr-brobot)
- [Evaluation] Fix structured outputs for databricks serving endpoints (#19572, @smoorjani)
- [Models / Scoring] Add dict to `PyFuncOutput` type alias for `ResponsesAgent`/`ChatAgent`/`ChatModel` (#19560, @copilot-swe-agent)
- [Tracking] Fix `enable_git_model_versioning` to work from subdirectories (#19529, @copilot-swe-agent)

Documentation updates:

- [Docs] fix: Remove `multi_class` argument from scikit-learn's `LogisticRegression` in docs (#20266, @SOORAJTS2001)
- [Docs] Add doc for distributed tracing (#20027, @WeichenXu123)
- [Docs] Add Judge Builder UI documentation (#20163, @danielseong1)
- [Docs] Add framework integration examples for AI Gateway query-endpoint page (#20137, @TomeHirata)
- [Docs] Add "Evaluation Examples" article (#19722, @achen530)
- [Docs] [1/3] Add gateway tracing guide for LiteLLM, OpenRouter, and Vercel AI Gateway (#20031, @B-Step62)
- [Docs] Update prompt optimization doc to include metaprompting (#19966, @chenmoneygithub)
- [Docs] Reorganize gateway page structure (#19968, @TomeHirata)
- [Build / Docs] Fix broken auth REST API documentation links (#19872, @copilot-swe-agent)
- [Docs] Add setup and query documentation for new AI Gateway (#19804, @TomeHirata)
- [Docs] Add additional eval dataset serialization examples (#19697, @BenWilson2)
- [Docs] ML-60766: Add dataset schema from managed content to SDK reference page (#19676, @achen530)
- [Docs / Prompts] Fix duplicate tags argument in `register_prompt` documentation example (#19591, @copilot-swe-agent)
- [Docs] Fix ML-59546 eval quickstart links to wrong place, add notebook version of eval quickstart (#19511, @achen530)
- [Docs] Add documentation for `KnowledgeRetention` scorer (#19478, @alkispoly-db)

Small bug fixes and documentation updates:

#20406, #20122, #20317, #20333, #20361, #20274, #20362, #20249, #20169, #20345, #20252, #20314, #20214, #20215, #20210, #20212, #20142, #20183, #20121, #20141, #20140, #20124, #20073, #20062, #20065, #19893, #19912, #19464, #19857, #19401, #19600, #19555, #19400, #19392, #19393, @B-Step62; #20323, #20263, #19982, #20218, #20143, #20146, #20145, #20064, #20117, #20144, #20110, #20050, #20017, #20116, #20118, #19989, #19953, #19836, #19915, #19955, #19952, #19940, #19939, #19938, #19937, #19877, #19874, #19869, #19867, #19865, #19837, #19835, #19834, #19864, #19873, #19833, #19825, #19876, #19799, #19798, #19793, #19771, #19770, #19635, #19634, #19633, #19632, #19624, #19622, #19621, #19620, #19631, #19619, #19747, #19609, #19608, #19607, #19606, #19604, #19603, #19602, #19601, #19588, #19587, #19581, #19585, #19610, #19590, #19580, #19579, #19578, #19577, #19576, #19234, @serena-ruan; #20378, #20385, #20205, #20237, #20193, #20171, #20155, #20170, #20132, #20097, #20100, #20101, #19736, #19717, #19716, #19759, #19718, #19714, #19713, #19712, #19711, #19840, #19710, #19709, #19708, #19777, #19707, @dbczumar; #20387, #19981, #19964, @bbqiu; #20390, #20334, #20208, #19978, #19980, #19875, #19854, #19816, #19815, #19796, #19806, #19785, #19789, #19769, #19748, #19773, #19782, #19706, #19523, #19505, #19450, #19482, #19458, #19433, #19431, #19455, #19417, #19426, #19424, @harupy; #20355, #20245, #20120, #20229, #20114, #20053, #20012, #19972, #20002, #19991, #19990, #19977, #19986, #19985, #19967, #19957, #19960, #19954, #19945, #19941, #19934, #19917, #19916, #19905, #19904, #19903, #19900, #19899, #19897, #19894, #19892, #19890, #19888, #19887, #19861, #19828, #19818, #19803, #19802, #19791, #19788, #19795, #19790, #19786, #19783, #19767, #19768, #19746, #19735, #19733, #19732, #19726, #19561, #19549, #19544, #19543, #19510, #19486, #19487, #19463, #19871, @copilot-swe-agent; #20308, #20264, #20109, #20181, #20180, #20177, #20134, #20107, #20015, #20007, #20008, #19930, #20006, #20005, #19965, #19942, #19944, #19950, #19936, #19947, #19948, #19946, #19870, #19824, #19823, #19856, #19863, #19858, #19860, #19849, #19822, #19765, #19792, #19764, #19763, #19618, #19453, #19452, #19404, #19390, #19290, @TomeHirata; #20350, #20203, #19675, #19677, #19674, #19476, #19447, @BenWilson2; #20286, #20157, #20051, #20216, #20200, #20213, #20194, #20072, #20195, #20175, #20039, #19844, #19935, #19696, #19451, #19409, @smoorjani; #20209, #20131, #19742, #19969, #19734, #19480, #19351, @daniellok-db; #20204, #20164, #20192, #19997, #19925, #19850, #19914, #19774, #19721, #19673, #19623, #19668, #19496, #19554, #19471, @danielseong1; #20037, #19884, #19846, #19843, #19813, #19454, #19391, #19322, #19388, #19307, #19382, @xsh310; #20130, @iyashk; #20147, #20030, #19962, #19826, @kevin-lyn; #20108, #20071, #19743, #20045, #20042, #19959, #19880, @SomtochiUmeh; #20025, #19662, #19749, #19738, #19419, @WeichenXu123; #19847, @jaceklaskowski; #19820, @Abhiii47; #19800, @shreenidhi2205; #19703, #19693, #19689, #19688, #19664, #19663, #19660, #19534, #19533, #19532, #19531, @hubertzub-db; #19652, @AMRUTH-ASHOK; #19493, #19495, @alkispoly-db; #16372, @mohammadsubhani; #19522, @pmeier

## 3.9.0rc0 (2026-01-15)

We're excited to announce MLflow 3.9.0rc0, a pre-release including several notable updates:

**Major New Features**:

- 🔮 **MLflow Assistant**: Figuring out the next steps to debug your apps and agents can be challenging. We're excited to introduce the MLflow Assistant, an in-product chatbot that can help you identify, diagnose, and fix issues. The assistant is backed by Claude Code, and directly passes context from the MLflow UI to Claude. Click on the floating "Assistant" button in the bottom right of the MLflow UI to get started!
- 📈 **Trace Overview Dashboard**: You can now get insights into your agent's performance at a glance with the new "Overview" tab in GenAI experiments. Many pre-built statistics are available out of the box, including performance metrics (e.g. latency, request count), quality metrics (based on assessments), and tool call summaries. If there are any additional charts you'd like to see, please feel free to raise an issue in the MLflow repository!
- ✨ **AI Gateway**: We're revamping our AI Gateway feature! AI Gateway provides a unified interface for your API requests, allowing you to route queries to your LLM provider(s) of choice. In MLflow 3.9.0rc0, the Gateway server is now located directly in the tracking server, so you don't need to spin up a new process. Additional features such as passthrough endpoints, traffic splits, and fallback models are also available, with more to come soon! For more detailed information, please take a look at the [docs](https://mlflow.org/docs/latest/genai/governance/ai-gateway/).
- 🔎 **Online Monitoring with LLM Judges**: Configure LLM judges to automatically run on your traces, without having to write a line of code! You can either use one of our [pre-defined judges](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/predefined/), or provide your own prompt and instructions to create custom metrics. Head to the new "Judges" tab within the GenAI Experiment UI to get started.
- 🤖 **Judge Builder UI**: Define and iterate on custom LLM judge prompts directly from the UI! Within the new "Judges" tab, you can create your own prompt for an LLM judge, and test-run it on your traces to see what the output would be. Once you're happy with it, you can either use it for online monitoring (as mentioned above), or use it via the Python SDK for your evals.
- 🔗 **Distributed Tracing**: Trace context can now be propagated across different services and processes, allowing you to truly track request lifecycles from end to end. The related APIs are defined in the `mlflow.tracing.distributed` module (with more documentation to come soon).
- 📚 **MemAlign - a new judge optimizer algorithm**: We're excited to introduce `MemAlignOptimizer`, a new algorithm that makes your judges smarter over time. It learns general guidelines from past feedback while dynamically retrieving relevant examples at runtime, giving you more accurate evaluations.

Stay tuned for the full release, which will be packed with even more features and bugfixes.

To try out this release candidate, please run:

`pip install mlflow==3.9.0rc0`

## 3.8.1 (2025-12-26)

MLflow 3.8.1 includes several bug fixes and documentation updates.

Bug fixes:

- [Tracking] Skip registering sqlalchemy store when sqlalchemy lib is not installed (#19563, @WeichenXu123)
- [Models / Scoring] fix(security): prevent command injection via malicious model artifacts (#19583, @ColeMurray)
- [Prompts] Fix prompt registration with model_config on Databricks (#19617, @TomeHirata)
- [UI] Fix UI blank page on plain HTTP by replacing crypto.randomUUID with uuid library (#19644, @copilot-swe-agent)

Small bug fixes and documentation updates:

#19539, #19451, #19409, @smoorjani; #19493, @alkispoly-db

## 3.8.0 (2025-12-19)

MLflow 3.8.0 includes several major features and improvements

### Major Features

- ⚙️ **Prompt Model Configuration**: Prompts can now include model configuration, allowing you to associate specific model settings with prompt templates for more reproducible LLM workflows. (#18963, #19174, #19279, @chenmoneygithub)
- ⏳ **In-Progress Trace Display**: The Traces UI now supports displaying spans from in-progress traces with auto-polling, enabling real-time debugging and monitoring of long-running LLM applications. (#19265, @B-Step62)
- ⚖️ **DeepEval Judges Integration**: New `get_judge` API enables using DeepEval's evaluation metrics as MLflow scorers, providing access to 20+ evaluation metrics including answer relevancy, faithfulness, and hallucination detection. (#18988, @smoorjani)
- 🛡️ **Conversational Safety Scorer**: New built-in scorer for evaluating safety of multi-turn conversations, analyzing entire conversation histories for hate speech, harassment, violence, and other safety concerns. (#19106, @joelrobin18)
- ⚡ **Conversational Tool Call Efficiency Scorer**: New built-in scorer for evaluating tool call efficiency in multi-turn agent interactions, detecting redundant calls, missing batching opportunities, and poor tool selections. (#19245, @joelrobin18)

### Important Notice

- **Collection of UI Telemetry**. From MLflow 3.8.0 onwards, MLflow will collect anonymized data about UI interactions, similar to the telemetry we collect for the Python SDK. If you manage your own server, UI telemetry is automatically disabled by setting the existing environment variables: `MLFLOW_DISABLE_TELEMETRY=true` or `DO_NOT_TRACK=true`. If you do not manage your own server (e.g. you use a managed service or are not the admin), you can still opt out personally via the new "Settings" tab in the MLflow UI. For more information, please read the documentation on [usage tracking](https://mlflow.org/docs/latest/community/usage-tracking/).

### Features:

- [Tracking] Add default passphrase support (#19360, @BenWilson2)
- [Tracing] Pydantic AI Stream support (#19118, @joelrobin18)
- [Docs] Deprecate Unity Catalog function integration in AI Gateway (#19457, @harupy)
- [Evaluation] Add basic RAGAS judges wrapping for MLflow (#19345, @SomtochiUmeh)
- [Tracking] Add `--max-results` option to mlflow experiments search (#19359, @alkispoly-db)
- [Tracking] Enhance encryption security (#19253, @BenWilson2)
- [Tracking] Fix and simplify Gateway store interfaces (#19346, @BenWilson2)
- [Evaluation] Add inference_params support for LLM Judges (#19152, @debu-sinha)
- [Tracing] Support batch span export to UC Table (#19324, @B-Step62)
- [Tracking] Add endpoint tags (#19308, @BenWilson2)
- [Docs / Evaluation] Add MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS to limit concurrent scorer execution (#19248, @debu-sinha)
- [Evaluation / Tracking] Enable search_datasets in Databricks managed MLflow (#19254, @alkispoly-db)
- [Prompts] render text prompt previews in markdown (#19200, @ispoljari)
- [UI] Add linked prompts filter for trace search tab (#19192, @TomeHirata)
- [Evaluation] Automatically wrap async functions when passed to predict_fn (#19249, @smoorjani)
- [Evaluation] [3/6][builtin judges] Conversational Role Adherence (#19247, @joelrobin18)
- [Tracking] [Endpoints] [1/x] Add backend DB tables for Endpoints (#19002, @BenWilson2)
- [Tracking] [Endpoints] [3/x] Entities base definitions (#19004, @BenWilson2)
- [Tracking] [Endpoints] [4/x] Abstract store interface (#19005, @BenWilson2)
- [Tracking] [Endpoints] [5/x] SQL Store backend for Endpoints (#19006, @BenWilson2)
- [Tracking] [Endpoints] [6/x] Protos and entities interfaces (#19007, @BenWilson2)
- [Tracking] [Endpoints] [7/x] Add rest store implementation (#19008, @BenWilson2)
- [Tracking] [Endpoints] [8/x] Add credential cache (#19014, @BenWilson2)
- [Tracking] [Endpoints] [9/x] Add provider, model, and configuration handling (#19009, @BenWilson2)
- [Evaluation / UI] Add show/hide visibility control for Evaluation runs chart view (#18797) (#18852, @pradpalnis)
- [Tracking] Add mlflow experiments get command (#19097, @alkispoly-db)
- [Server-infra] [ Gateway 1/10 ] Simplify secrets and masked secrets with map types (#19440, @BenWilson2)

### Bug fixes:

- [Tracing / UI] Branch 3.8 patch: Fix GraphQL SearchRuns filter using invalid attribute key in trace comparison (#19526, @WeichenXu123)
- [Scoring / Tracking] Fix artifact download performance regression (#19520, @copilot-swe-agent)
- [Tracking] Fix SQLAlchemy alias conflict in `_search_runs` for dataset filters (#19498, @fredericosantos)
- [Tracking] Add auth support for GraphQL routes (#19278, @BenWilson2)
- [] Fix SQL injection vulnerability in UC function execution (#19381, @harupy)
- [UI] Fix MultiIndex column search crash in dataset schema table (#19461, @copilot-swe-agent)
- [Tracking] Make datasource failures fail gracefully (#19469, @BenWilson2)
- [Tracing / Tracking] Fix litellm autolog for versions >= 1.78 (#19459, @harupy)
- [Model Registry / Tracking] Fix SQLAlchemy engine connection pool leak in model registry and job stores (#19386, @harupy)
- [UI] [Bug fix] Traces UI: Support filtering on assessments with multiple values (e.g. error and boolean) (#19262, @dbczumar)
- [Evaluation / Tracing] Fix error initialization in Feedback (#19340, @alkispoly-db)
- [Models] Switch container build to subprocess for Sagemaker (#19277, @BenWilson2)
- [Scoring] Fix scorers issue on Strands traces (#18835, @joelrobin18)
- [Tracking] Stop initializing backend stores in artifacts only mode (#19167, @mprahl)
- [Evaluation] Parallelize multi-turn session evaluation (#19222, @AveshCSingh)
- [Tracing] Add safe attribute capture for pydantic_ai (#19219, @BenWilson2)
- [Model Registry] Fix UC to UC copying regression (#19280, @BenWilson2)
- [Tracking] Fix artifact path traversal vector (#19260, @BenWilson2)
- [UI] Fix issue with auth controls on system metrics (#19283, @BenWilson2)
- [Models] Add context loading for ChatModel (#19250, @BenWilson2)
- [Tracing] Fix trace decorators usage for LangGraph async callers (#19228, @BenWilson2)
- [Tracking] Update docker compose to use --artifacts-destination not --default-artifact-root (#19215, @B-Step62)
- [Build] Reduce clint error message verbosity by consolidating README instructions (#19155, @copilot-swe-agent)

### Documentation updates:

- [Docs] Add specific references for correctness scorers (#19472, @BenWilson2)
- [Docs] Add documentation for Fluency scorer (#19481, @alkispoly-db)
- [Docs] Update eval quickstart to put all code into a script (#19444, @achen530)
- [Docs] Add documentation for `KnowledgeRetention` scorer (#19478, @alkispoly-db)
- [Evaluation] Fix non-reproducible code examples in deep-learning.mdx (#19376, @saumilyagupta)
- [Docs / Evaluation] fix: Confusing documentation for `mlflow.genai.evaluate()` (#19380, @brandonhawi)
- [Docs] Deprecate model logging of OpenAI flavor (#19325, @TomeHirata)
- [Docs] Add rounded corners to video elements in documentation (#19231, @copilot-swe-agent)
- [Docs] Sync Python/TypeScript tab selections in tracing quickstart docs (#19184, @copilot-swe-agent)

Small bug fixes and documentation updates:

#19497, #19358, #19322, #19383, #19288, #19287, #19230, #19225, @xsh310; #19504, @WeichenXu123; #19499, #19465, #19241, @B-Step62; #19479, #19385, #19297, #19347, #19314, #19286, #19269, @TomeHirata; #18894, @BnnaFish; #19480, #19427, #19351, #19312, #19292, #19303, #19291, #19418, #19395, #19240, #19267, #19102, #19082, #19076, @daniellok-db; #19463, #19370, #19369, #19368, #19367, #19366, #19363, #19354, #19302, #19272, #19266, #19258, #19255, #19242, #19236, #19235, #19203, #19214, #19212, #19210, #19204, #19197, #19196, #19194, #19190, #19182, #19178, #19179, #19163, #19157, #19150, #19137, #19132, #19114, #19115, #19113, #19112, #19111, #19110, #19107, #19091, #19090, #19078, @copilot-swe-agent; #19437, @SomtochiUmeh; #19420, #19329, #19317, #19207, #19086, @kevin-lyn; #19339, #19263, #19438, #19412, #19411, #19355, #19341, #19034, #19029, #19252, @smoorjani; #19416, #19399, #19402, #19353, #19313, #19296, #19294, #19264, #19202, #19206, #19165, #19161, #19158, #19126, #19147, #19099, @harupy; #19357, #19343, #19342, #19335, #19261, #19226, #19227, @BenWilson2; #19344, #19331, #19270, #19239, #19211, @serena-ruan; #19323, @bbqiu; #19373, @alkispoly-db; #19320, #19311, @kriscon-db; #19309, @stefanwayon; #19063, @cyficowley; #19160, @Killian-fal; #19142, #19141, @dbczumar; #19089, @hubertzub-db; #19098, @achen530

## 3.7.0 (2025-12-05)

MLflow 3.7.0 includes several major features and improvements for GenAI Observability, Evaluation, and Prompt Management.

### Major Features

- 📝 **Experiment Prompts UI**: New prompts functionality in the experiment UI allows you to manage and search prompts directly within experiments, with support for filter strings and prompt version search in traces. (#19156, #18919, #18906, @TomeHirata)
- 💬 **Multi-turn Evaluation Support**: Enhanced `mlflow.genai.evaluate` now supports multi-turn conversations, enabling comprehensive assessment of conversational AI applications with DataFrame and list inputs. (#18971, @AveshCSingh)
- ⚖️ **Trace Comparison**: New side-by-side comparison view in the Traces UI allows you to analyze and debug LLM application behavior across different runs, making it easier to identify regressions and improvements. (#17138, @joelrobin18)
- 🌐 **Gemini TypeScript SDK**: Auto-tracing support for Google's Gemini in TypeScript, expanding MLflow's observability capabilities for JavaScript/TypeScript AI applications. (#18207, @joelrobin18)
- 🎯 **Structured Outputs in Judges**: The `make_judge` API now supports structured outputs, enabling more precise and programmatically consumable evaluation results. (#18529, @TomeHirata)
- 🔗 **VoltAgent Tracing**: Added auto-tracing support for VoltAgent, extending MLflow's observability to this AI agent framework. (#19041, @joelrobin18)

### Breaking Changes

- [Tracking] SQLite is now the default backend for the MLflow Tracking server. (#18497, @harupy)
- [Models] Remove deprecated `diviner` flavor (#18808, @copilot-swe-agent)
- [Models] Remove deprecated `promptflow` flavor (#18805, @copilot-swe-agent)

### Features

- [Tracking] Create parent directories for SQLite database files (#19205, @harupy)
- [Prompts] Link Prompts and Experiments when prompts are loaded/registered (#18883, @TomeHirata)
- [Tracking] Include environment variable fallback for SGC run resumption (#19143, @artjen)
- [Tracking] Add support for SGC run resumption from Databricks Jobs (#19015, @artjen)
- [Evaluation] Add `--builtin/-b` flag to `mlflow scorers list` command (#19095, @alkispoly-db)
- [Tracing] Pydantic AI Chat UI support (#18777, @joelrobin18)
- [Tracking] Add auth support for scorers (#18699, @BenWilson2)
- [Evaluation] Remove experimental flags from scorers (#18122, @BenWilson2)
- [Evaluation] Add description field to all built-in scorers (#18547, @alkispoly-db)

### Bug Fixes

- [Tracing] Handle traces with third-party generic root span (#19217, @B-Step62)
- [Tracing] Fix OTLP endpoint path handling per OpenTelemetry spec (#19154, @harupy)
- [Tracing] Add gzip/deflate Content-Encoding support to OTLP traces endpoint (#19024, @Miaoxiang-philips)
- [Tracing] Add missing `_delete_trace_tag_v3` API (#18813, @Tian-Sky-Lan)
- [Tracing] Fix bug in chat sessions view where new sessions created after UI launch are not visible due to incorrect timestamp filtering (#18928, @dbczumar)
- [Tracing] Fix OTLP proto conversion for empty list/dict (#18958, @B-Step62)
- [Tracing] Agno V2 fixes (#18345, @joelrobin18)
- [Tracing] Fix `/v1/traces` endpoint to return protobuf instead of JSON (#18929, @copilot-swe-agent)
- [Tracing] Pin `click!=8.3.0` in MCP extra to fix MCP server failure (#18748, @copilot-swe-agent)
- [Tracing] Fix MCP server `uv` installation command for external users (#18745, @copilot-swe-agent)
- [Evaluation] Fix trace-based scorer evaluation by using agentic judge adapter (#19123, @alkispoly-db)
- [Evaluation] Fix managed scorer registration failure (#19146, @xsh310)
- [Evaluation] Fix `InstructionsJudge` using scorer description as assessment value (#19121, @alkispoly-db)
- [Evaluation] Add validation to correctness judge expectation fields (#19026, @smoorjani)
- [Evaluation] Fix model URI underscore handling (#18849, @RohanRouth)
- [Evaluation] Fix `evaluate_traces` MCP tool error: use `result_df` instead of `tables` (#18825, @alkispoly-db)
- [Evaluation] Fix Bedrock Anthropic adapter by adding required `anthropic_version` field (#17744, @harupy)
- [Evaluation] Fix migration for pre-existing auth tables (#18793, @BenWilson2)
- [Tracking] Fix tracking URI propagation (#18023, @shaperilio)
- [Tracking] Fix `SqlLoggedModelMetric` association with `experiment_id` (#18382, @mcompen)
- [Tracking] Add Flask routes to auth validators (#18486, @BenWilson2)
- [Tracking] Add missing proto handler for Experiment association handling for datasets (#18769, @BenWilson2)
- [UI] Show full dataset record content and add search bar in evaluation datasets UI (#19000, @dbczumar)
- [UI] Request TraceInfo and Trace Assessments from a relative API path (#19032, @kbolashev)
- [UI] Define `LoggedModelOutput.to_dictionary()` so `LoggedModelOutput` and runs containing them can be JSON serialized (#19017, @nicklamiller)
- [UI] Fix router issue in TracesUI page (#19044, @joelrobin18)
- [Build] Fix `mlflow gc` to remove model artifacts (#17282, @joelrobin18)
- [Build] Fix Click 8.3.0 `Sentinel.UNSET` handling in MCP server (#18858, @harupy)
- [Build] Add bucket-ownership checks for Amazon S3 (#18542, @kingroryg)
- [Docs] Fix Python indentation in custom trace quickstart example (#19185, @copilot-swe-agent)
- [Docs] Fix property blocks rendering horizontally in API documentation (#19125, @copilot-swe-agent)
- [Docs] Fix CLI link missing api_reference prefix in documentation sidebars (#18893, @copilot-swe-agent)
- [Docs] Fix notebook download URLs to use versioned paths (#18806, @harupy)
- [Docs] Fix documentation redirects for removed getting-started pages (#18789, @copilot-swe-agent)
- [Models] Fix shared cluster Py4j statefulness issue (#19139, @BenWilson2)
- [Models] Prevent symlink path traversal in local artifact store (#18964, @BenWilson2)

### Documentation Updates

- [Docs] Add LangGraph optimization guide (#19180, @TomeHirata)
- [Docs] Add documentation for milestone 1 of multi-turn evaluation support (#19033, @smoorjani)
- [Docs] Update transformers and sentence transformers docs (#18925, @BenWilson2)
- [Docs] Clean up Classic Eval docs (#19013, @BenWilson2)
- [Docs] Improve documentation for `prompt_template` (#19105, @ingo-stallknecht)
- [Docs] Fix typos in ML documentation main page (#19048, @copilot-swe-agent)
- [Docs] Convert documentation GIF animations to MP4 videos (#18946, @harupy)
- [Docs] Improve readability by adjusting sidebar layout and style (#18937, @kevin-lyn)
- [Docs] Clean up scikit-learn docs (#18794, @BenWilson2)
- [Docs] Clean up XGBoost docs (#18790, @BenWilson2)
- [Docs] Clean up TensorFlow docs (#18850, @BenWilson2)
- [Docs] Use the correct OTLP HTTP exporter in OTel collector YAML (#18930, @Miaoxiang-philips)
- [Docs] Clean up SpaCy and Keras docs (#18895, @BenWilson2)
- [Docs] Fix contents in tracing doc pages (#18750, @B-Step62)
- [Docs] Improve file store deprecation warning messages (#18900, @harupy)
- [Docs] Clean up the MLflow 3 docs content (#18871, @BenWilson2)
- [Docs] Add multi-turn judge creation with `make_judge` API and direct judge invocation (#18897, @xsh310)
- [Docs] Clean up PyTorch docs (#18816, @BenWilson2)
- [Docs] Clean up Prophet docs (#18814, @BenWilson2)
- [Docs] Clean up SparkML docs (#18811, @BenWilson2)
- [Docs] Clean up the traditional ML landing page (#18799, @BenWilson2)
- [Docs] Clean up the Deep Learning landing page (#18820, @BenWilson2)
- [Docs] Clean up evaluation datasets docs (#18766, @BenWilson2)
- [Docs] Fix OpenTelemetry documentation (#18810, @joelrobin18)
- [Docs] Clarify `mlflow gc` command behavior for pinned runs and registered models (#18704, @copilot-swe-agent)

Small bug fixes and documentation updates:

#19220, #19140, #19141, #18984, #18985, #18822, @dbczumar; #19148, @ingo-stallknecht; #19183, #19201, #19130, #19049, #19030, #18778, #18780, #18556, #18555, @serena-ruan; #19153, #19181, #18784, #18783, #18802, #18881, #18695, #18879, #18782, #18845, #18787, #18786, #18590, @B-Step62; #19208, #19021, #19023, #18723, #18622, @smoorjani; #13314, @alokshenoy; #19138, #19171, #19146, #19067, #19064, #19045, #18968, #18967, #19018, #18966, #18990, #18912, @xsh310; #19168, @mcompen; #19145, #18702, #18642, @BenWilson2; #19126, #19022, #18951, #18887, #18954, #18949, #18934, #18914, #18903, #18877, #18859, #18838, #18828, #18821, #18717, #18710, #18756, #18713, @harupy; #18890, #18862, #18836, #18792, #18818, #18579, @TomeHirata; #19084, #18886, #18911, #18904, #18885, #18837, #18795, #18646, @daniellok-db; #18992, #19025, #19020, #18950, @kevin-lyn; #19069, #19072, #19043, #19027, #19028, #19019, #18995, #18997, #18989, #18991, #18987, #18983, #18980, #18979, #18974, #18972, #18969, #18948, #18940, #18942, #18939, #18938, #18933, #18932, #18931, #18915, #18882, #18865, #18861, #18860, #18846, #18841, #18830, #18824, #18823, #18819, #18789, #18804, #18779, #18775, #18772, #18704, #18606, #18748, #18746, #18745, #18743, #18732, #18737, #18736, #18729, #18718, #18703, #18693, #18686, #18682, #18633, #18675, #18671, #18653, #18652, @copilot-swe-agent; #19001, #18945, @danielseong1; #18815, @kevin-wangg; #19039, #18898, @AveshCSingh; #18742, @Killian-fal; #18923, @HomeLH; #18922, #18920, @UnfixedMold; #18798, @WeichenXu123; #18776, @pcliupc; #18417, @shaperilio

## 3.7.0rc0 (2025-11-27)

MLflow 3.7.0rc0 includes several major features and improvements!

### Major Features

- ⚖️ **Trace Comparison**: New UI feature allowing side-by-side comparison of traces to analyze and debug LLM application behavior across different runs. (#17138, @joelrobin18, @daniellok-db)
- 💬 **Multi-turn conversation support for Evaluation**: Enhanced evaluation support for multi-turn conversations in `mlflow.genai.evaluate`, enabling comprehensive assessment of conversational AI applications. (#18971, #19039, @AveshCSingh)
- 🔎 **Full Text Trace Search from UI**: Search across all trace content directly from the UI, making it easier to find specific traces by searching through inputs, outputs, and span details. (#18683, @dbczumar)
- 🌐 **Gemini TypeScript SDK**: Auto-tracing support for Gemini in TypeScript, expanding MLflow's observability capabilities for JavaScript/TypeScript AI applications. (#18207, @joelrobin18)

### Breaking Changes

- **SQLite as Default Backend**: MLflow now uses SQLite as the default backend instead of file-based storage, unless existing mlruns data is detected. This improves performance and reliability for tracking experiments. (#18497, @harupy)
- **Removed Deprecated Flavors**: The `diviner` and `promptflow` flavors have been removed from MLflow. Please migrate to supported alternatives. (#18808, #18805, @copilot-swe-agent)

### Important Notice

- **Installation ID for Telemetry**: MLflow now generates a unique installation ID (a randomly generated UUID) for telemetry purposes to better understand usage patterns. This ID is fully anonymous and persists across sessions. Telemetry can be disabled anytime by setting `MLFLOW_DISABLE_TELEMETRY=true` or `DO_NOT_TRACK=true`. See the [usage tracking documentation](https://mlflow.org/docs/latest/community/usage-tracking/) for details. (#18881, @B-Step62)

Stay tuned for the full release, which will be packed with more features and bugfixes.

To try out this release candidate, please run:

`pip install mlflow==3.7.0rc0`

## 3.6.0 (2025-11-07)

MLflow 3.6.0 includes several major features and improvements for AI Observability, Experiment UI, Agent Evaluation and Deployment.

- 🔗 **Full OpenTelemetry Support in OSS Server**: MLflow now offers comprehensive OpenTelemetry integration, allowing you to ingest OpenTelemetry traces into MLflow and use both SDK seamlessly together. (#18540, #18532, #18357, @B-Step62, @serena-ruan)
- 💬 **Session-level View in Trace UI**: New chat sessions tab provides a dedicated view for organizing and analyzing related traces at the session level, making it easier to track conversational workflows. (#18594, @daniellok-db)
- 🧭 **New experiment tab bar**: The experiment tab navigation bar has been moved from the top of the page to the left side. As MLflow continues to grow, this layout provides more room to add new tabs while keeping everything easy to find. (#18594, @daniellok-db)
- 🚀 **New Supported Frameworks in TypeScript Tracing SDK**: Auto-tracing support for **Vercel AI SDK**, **Gemini**, **Anthropic**, **Mastra** in TypeScript, expanding MLflow's observability capabilities across popular JavaScript/TypeScript frameworks. (#18402, @B-Step62)
- 💰 **Tracking Judge Cost and Traces**: Comprehensive tracking of LLM judge evaluation costs and traces, providing visibility into evaluation expenses and performance with automatic cost calculation and rendering. (#18481, #18484, @B-Step62)
- ⚙️ **Agent Server**: New agent server infrastructure for managing and deploying scoring agents with enhanced orchestration capabilities. (#18596, @bbqiu)

Breaking changes:

- Deprecate pmdarima, promptflow, diviner flavors (#18597, #18577, @copilot-swe-agent)
- Drop numbering suffix (`_1`, `_2`, ...) from span names (#18531, @serena-ruan)

Features:

- [Tracing] Add RLIKE operator support for trace search (#18591, @serena-ruan)
- [Tracing] Attributes translation for OpenTelemetry clients (#18532, @serena-ruan)
- [Tracing] Implement auto-tracing logic for Vercel AI SDK (#18402, @B-Step62)
- [Tracing] Anthropic Typescript SDK (#18189, @joelrobin18)
- [Tracing] Support search by span details for traces in OSS MLflow server (#17918, @serena-ruan)
- [Tracing] Minor clean up for the trace summary view (#18436, @B-Step62)
- [Tracing] Log assessments to DSPy eval traces (#18136, @B-Step62)
- [Tracking] Add support for using the same DB for tracking and auth (#18384, @BenWilson2)
- [Tracking] Make Pytorch lightning autologging support logging model signature (#18510, @WeichenXu123)
- [Tracking] Make `mlflow.pytorch` pyfunc loader supporting pytorch forecasting model (#18428, @WeichenXu123)
- [Tracking] Job backend: Support creating virtual python environment for job execution (#18111, @WeichenXu123)
- [Evaluation] Add `search_traces` tool for agentic judge (#18228, @dbrx-euirim)
- [Evaluation] Record and render LLM judge cost (#18481, @B-Step62)
- [Evaluation] Frontend adjustments for handle judge traces (#18485, @B-Step62)
- [Evaluation] Record judge traces (#18484, @B-Step62)
- [Evaluation] Add support for profile usage in Databricks Agents dataset API operat… (#18431, @BenWilson2)
- [Evaluation] Add mlflow traces eval CLI command (#18069, @alkispoly-db)
- [Evaluation] Add mlflow scorers register-llm-judge CLI command (#18330, @alkispoly-db)
- [Evaluation] Add description property to Scorer interface (#18383, @alkispoly-db)
- [Evaluation] Allow passing empty scorer list for manual result comparison (#18265, @B-Step62)
- [Scoring] Introduce Agent Server (#18596, @bbqiu)
- [UI] Add chat sessions tab (#18594, @daniellok-db)
- [UI] Child Parent Link (#17248, @joelrobin18)
- [Models] Use UBJSON format as default for XGBoost models (#18420, @harupy)
- [Models] Support Langchain 1.x (#18490, @BenWilson2)
- [Model Registry] Add deprecation warnings for filesystem backends (#18524, @harupy)
- [Model Registry] Allow for skipping pip installation while packing environment for model serving (#18448, @juntai-zheng)
- [Gateway] Add configuration option for long-running deployments client requests (#18363, @BenWilson2)
- [Gateway] Make Openai, Anthropic, Gemini provider supporting streamed function calling response (#18367, #18328, #18294, @WeichenXu123)
- [Gateway] Add traffic route to multiple endpoints (#18064, @WeichenXu123)
- [Docs] Add Sticky Header to CodeBlock in MLflow/DOCS Code Examples (#18508, @PavithraNelluri)
- [Build / Evaluation] Add CLI command to list registered scorers by experiment (#18255, @alkispoly-db)

Bug fixes:

- [Evaluation] Fix plugin incompatibility with circular import (#18599, @BenWilson2)
- [Tracing] Paginate `delete_traces` calls to Databricks MLflow server (#18563, @dbrx-euirim)
- [Artifacts] Fix handling of `pathlib.Path` in `validation.py` (#16660, @benglewis)
- [Tracking] Enhance SqlAlchemyStore to include model outputs in run search results (#18568, @TomeHirata)
- [Prompts] Fix typo in gepa version (#18423, @TomeHirata)
- [Tracking] Add validation checks for search runs (#18487, @BenWilson2)
- [Tracking] Fix: Update run to use the new run name when resuming an existing run (#18511, @WeichenXu123)
- [UI] Fix search filter for metrics/params with spaces in names (#18503, @serena-ruan)
- [Evaluation] Remove the ability to register or load custom scorers (#18493, @BenWilson2)
- [UI] Fix assessment editing UI resetting field values when selecting name (#18474, @serena-ruan)
- [Evaluation] Add specificity to the system prompt for metrics (#18460, @BenWilson2)
- [Evaluation] [Eval #2] Support evaluating traces and linking to run in OSS (#18415, @B-Step62)
- [Tracking] Disable autologging for pytorch forecasting model predict method (#18444, @WeichenXu123)
- [Evaluation / Tracing] Reuse traces in genai.evaluate when endpoint uses dual-write mode (#18403, @harupy)
- [UI] Remove X-Frame-Options for notebook trace renderer (#18446, @TomeHirata)
- [Evaluation] Adjust util for remote tracking server declaration (#18411, @BenWilson2)
- [Evaluation / UI] Fix evaluation runs table link to point to traces tab instead of overview (#18332, @ritoban23)
- [Models] fix-streaming (#18337, @BenWilson2)
- [Evaluation / Tracing / Tracking] Job backend: Fix job store sql engine race condition (#18233, @WeichenXu123)
- [Evaluation] Add atomicity to job_start API (#18226, @BenWilson2)
- [Evaluation / Tracking] Job backend: Eager launch huey consumer to prevent Huey race condition (#18220, @WeichenXu123)

Documentation updates:

- [Docs] Add basic doc for Otel support (#18623, @B-Step62)
- [Docs] clarify datasets package requirement (#18610, @BenWilson2)
- [Evaluation] Deprecate v2 eval (#18470, @B-Step62)
- [Docs / UI] Add Sticky Header to CodeBlock in MLflow/DOCS Code Examples (#18508, @PavithraNelluri)
- [Docs] [Doc; 1/N] Clean up getting started for classical ML/DL (#18379, @B-Step62)
- [Docs] AI-gateway-revamp: Update doc (#18397, @WeichenXu123)
- [Docs] Fix documentation: update deprecated pandas fillna usage in classic-ml tutorial (#17927, @Kalindu-C)

Small bug fixes and documentation updates:

#18735, #18429, #18530, #18416, #18401, #18400, #18465, #18453, #18414, #18421, @B-Step62; #18641, #18631, #18629, #18605, #18426, #18603, #18526, #18587, #18583, #18564, #18536, #18544, #18567, #18565, #18533, #18535, #18501, #18498, #18368, #18357, #18471, #18476, #18356, #18214, #17975, @serena-ruan; #18600, #18604, #18602, #18566, #18549, #18538, #18517, #15849, #18492, #18468, #18475, #18469, #18467, #18452, #18449, #18450, #18447, #18442, #18327, #18395, #18418, #18350, #18278, #18242, #18234, #18203, #18175, #18210, @harupy; #18625, #18424, #18028, @daniellok-db; #18616, #18615, #18607, #18598, #18588, #18586, #18584, #18572, #18580, #18571, #18554, #18553, #18552, #18551, #18548, #18546, #18528, #18527, #18525, #18521, #18520, #18515, #18519, #18518, #18506, #18507, #18505, #18502, #18495, #18494, #18472, #18463, #18464, #18462, #18443, #18440, #18399, #18394, #18393, #18392, #18390, #18389, #18380, #18376, #18378, #18377, #18366, #18362, #18361, #18343, #18340, #18318, #18311, #18307, #18269, #18268, #18261, #18260, #18259, #18258, #18257, #18256, #18253, #18254, #18252, #18250, #18243, #18238, #18213, #18206, #18198, #18184, #18179, @copilot-swe-agent; #18578, #18569, @TomeHirata; #18575, @dbrx-euirim; #18570, #18116, #18360, #18351, @WeichenXu123; #18513, #18461, #18430, #18336, @BenWilson2; #18459, @smoorjani; #18488, @raymondzhou-db; #18334, @NJAHNAVI2907

## 3.6.0rc0 (2025-11-03)

MLflow 3.6.0rc0 includes several major features and improvements!

- Full OpenTelemetry Support in OSS Server
- Session-level View in Trace UI
- New experiment tab bar
- Vercel AI Support in TypeScript Tracing SDK
- Tracking Judge Cost and Traces
- Agent Server

Stay tuned for the full release, which will be packed with more features and bugfixes.

To try out this release candidate, please run:

`pip install mlflow==3.6.0rc0`

## 3.5.1 (2025-10-21)

MLflow 3.5.1 is a patch release that includes several bug fixes and improvements.

Features:

- [CLI] Add CLI command to list registered scorers by experiment (#18255, @alkispoly-db)
- [Deployments] Add configuration option for long-running deployments client requests (#18363, @BenWilson2)
- [Deployments] Create `set_databricks_monitoring_sql_warehouse_id` API (#18346, @dbrx-euirim)
- [Prompts] Show instructions for prompt optimization on prompt registry (#18375, @TomeHirata)

Bug fixes:

- [Evaluation] Validate if trace is None before accessing the value in mlflow.genai.evaluate (#18285, @srinathmkce)
- [Evaluation] Revert "Add atomicity to job_start API (#18226)" (@serena-ruan)
- [MCP] Move fastmcp to optional mcp extra (#18422, @harupy)
- [Model Registry] Fix serialization bug in file store (#18365, @BenWilson2)
- [Scoring] Pin uvloop<0.22 to fix mlserver compatibility (#18370, @harupy)
- [Tracing] Fix a forward-compatibility issue with Span to_dict (#18439, @serena-ruan)
- [Tracing] Whitelist notebook trace UI renderer to allow display with default security settings (#18446, @TomeHirata)
- [Tracing] Fix attribute error in StrandsAgent tracing (#18409, @B-Step62)
- [Tracing] Adjust truncation logic in trace previews (#18412, @BenWilson2)
- [Tracing] Revert "Fix response handling in log_spans (#18280)" (#18349, @serena-ruan)
- [Tracking] Adjust util for remote tracking server declaration (#18411, @BenWilson2)
- [Tracking] Handle Databricks FMAPI style in openai autolog (#18354, @TomeHirata)
- [Tracking] Fetch config after adding first record (#18338, @serena-ruan)
- [UI] Fix span ID parsing in the UI (#18419, @daniellok-db)
- [UI] Fix Chat message parsing within the trace summary view modal (#18454, @daniellok-db)
- [UI] Fix an issue with display of the assessments pane in the UI (#18333, @BenWilson2)

Documentation updates:

- [Docs] Fix Kubernetes Deployment Tutorial Code (#18381, @Maeril)
- [Docs] Update the documentation around requirements for optimize_prompts (#18398, @TomeHirata)
- [Docs] Fix example FastAPI in track user sessions (#18388, @maxscheijen)

## 3.5.0 (2025-10-16)

MLflow 3.5.0 includes several major features and improvements!

### Major Features

- ⚙️ **Job Execution Backend**: Introduced a new job execution backend infrastructure for running asynchronous tasks with individual execution pools, job search capabilities, and transient error handling. (#17676, #18012, #18070, #18071, #18112, #18049, @WeichenXu123)
- 🎯 **Flexible Prompt Optimization API**: Introduced a new flexible API for prompt optimization with support for model switching and the GEPA algorithm, enabling more efficient prompt tuning with fewer rollouts. See the [documentation](https://mlflow.org/docs/latest/genai/prompt-registry/optimize-prompts/) to get started. (#18183, #18031, @TomeHirata)
- 🎨 **Enhanced UI Onboarding**: Improved in-product onboarding experience with trace quickstart drawer and updated homepage guidance to help users discover MLflow's latest features. (#18098, #18187, @B-Step62)
- 🔐 **Security Middleware for Tracking Server**: Added a security middleware layer to protect against DNS rebinding, CORS attacks, and other security threats. Read the [documentation](https://mlflow.org/docs/latest/self-hosting/security/network/) for configuration details. (#17910, @BenWilson2)

### Features

- [Tracing / Tracking] Add `unlink_traces_from_run` batch operation (#18316, @harupy)
- [Tracing] Add batch trace link/unlink operations to DatabricksTracingRestStore (#18295, @harupy)
- [Tracking] Claude Code SDK autologging support (#18022, @smoorjani)
- [Tracing] Add support for reading trace configuration from environment variables (#17792, @joelrobin18)
- [Tracking] Mistral tracing improvements (#16370, @joelrobin18)
- [Tracking] Gemini token count tracking (#16248, @joelrobin18)
- [Tracking] Gemini streaming support (#16249, @joelrobin18)
- [Tracking] CrewAI token count tracking with documentation updates (#16373, @joelrobin18)
- [Evaluation] Allow passing empty scorer list for manual result comparison (#18265, @B-Step62)
- [Evaluation] Log assessments to DSPy evaluation traces (#18136, @B-Step62)
- [Evaluation] Add support for trace inputs to built-in scorers (#17943, @BenWilson2)
- [Evaluation] Add synonym handling for built-in scorers (#17980, @BenWilson2)
- [Evaluation] Add span timing tool for Agent Judges (#17948, @BenWilson2)
- [Evaluation] Allow disabling evaluation sample check (#18032, @B-Step62)
- [Evaluation] Reduce verbosity of SIMBA optimizer logs when aligning judges (#17795, @BenWilson2)
- [Evaluation] Add `__repr__` method for Judges (#17794, @BenWilson2)
- [Prompts] Add prompt registry support to MLflow webhooks (#17640, @harupy)
- [Prompts] Prompt Registry Chat UI (#17334, @joelrobin18)
- [UI] Delete parent and child runs together (#18052, @joelrobin18)
- [UI] Added move to top, move to bottom for charts (#17742, @joelrobin18)
- [Tracking] Use sampling data for run comparison to improve performance (#17645, @lkuo)
- [Tracking] Add optional 'outputs' column for evaluation dataset records (#17735, @WeichenXu123)

### Bug Fixes

- [Tracing] Fix parent run resolution mechanism for LangChain (#17273, @B-Step62)
- [Tracing] Add client-side retry for `get_trace` to improve reliability (#18224, @B-Step62)
- [Tracing] Fix OpenTelemetry dual export (#18163, @B-Step62)
- [Tracing] Suppress false warnings from span logging (#18092, #18276, @B-Step62)
- [Tracing] Fix OpenTelemetry resource attributes not propagating correctly (#18019, @xiaosha007)
- [Tracing] Fix DSPy prompt display (#17988, @B-Step62)
- [Tracing] Fix usage aggregation to avoid ancestor duplication (#17921, @TomeHirata)
- [Tracing] Fix double counting in Strands tracing (#17855, @joelrobin18)
- [Tracing] Fix `to_predict_fn` to handle traces without tags field (#17784, @harupy)
- [Tracing] URL-encode trace tag keys in `delete_trace_tag` to prevent 404 errors (#18232, @copilot-swe-agent)
- [Tracking] Fix Claude Code autologging inputs not displaying (#17858, @smoorjani)
- [Tracking] Fix runs with 0-valued metrics not appearing in experiment list contour plots (#17916, @WeichenXu123)
- [Tracking] Fix DSPy run display (#18137, @B-Step62)
- [Tracking] Allow list of types in tools JSON Schema for OpenAI autolog (#17908, @fedem96)
- [Tracking] Set tracking URI environment variable for job runner (#18073, @WeichenXu123)
- [Evaluation] Add atomicity to `job_start` API (#18226, @BenWilson2)
- [Evaluation] Fix trace ingest for outputs in `merge_records()` API (#18047, @BenWilson2)
- [Evaluation] Fix judge regression (#18039, @B-Step62)
- [Evaluation] Fix judges to use non-empty user messages for Anthropic model compatibility (#17935, @dbczumar)
- [Evaluation] Fix endpoints error in judge (#18048, @joelrobin18)
- [Model Registry] Fix creating model versions from non-Databricks tracking to Databricks Unity Catalog registry (#18244, @austinwarner-8451)
- [Model Registry] Fix registry URI instantiation for artifact download (#17982, @arpitjasa-db)
- [Model Registry] Include original error details in Unity Catalog model copy failure messages (#17997, @harupy)
- [Model Registry] Fix webhook delivery to exit early for FileStore instances (#18015, @copilot-swe-agent)
- [Prompts] Fix error suppression during prompt alias resolution when `allow_missing` is set (#17541, @mr-brobot)
- [UI] General UI improvements (#18281, @joelrobin18)
- [Models] Fix dataset issue (#18081, @joelrobin18)
- [Models] Forward dataset name and digest to PolarsDataset's `to_evaluation_dataset` method (#17886, @sadelcarpio)
- [Build] Fix `mlflow server` exiting immediately when optional `huey` package is missing (#18016, @harupy)
- [Scoring] Fix chat completion arguments (#18248, @aravind-segu)

### Documentation Updates

- [Docs] Add self-hosted documentation support (#17986, @B-Step62)
- [Docs] Add GitHub feature requests section to GenAI documentation (#18342, @TomeHirata)
- [Docs] Update Claude Code SDK tracing documentation (#18026, @smoorjani)
- [Docs] Add documentation for Analyze Experiment MCP/CLI command (#17978, @nsthorat)
- [Docs] Add deprecation notice for custom prompt judge (#18287, @smoorjani)
- [Docs] Overhaul scorer documentation (#17930, @B-Step62)
- [Docs] Add default optimizer documentation (#17814, @BenWilson2)
- [Docs] Update TypeScript SDK contribution documentation (#17995, @joelrobin18)
- [Docs] Fix Postgres 18+ mount path in documentation (#18192, @soyun11)
- [Docs] Fix typo: correct variable name from `max_few_show_examples` to `max_few_shot_examples` (#18246, @srinathmkce)
- [Docs] Replace single quotes with double quotes for Windows compatibility (#18266, @PavithraNelluri)
- [Docs] Fix typo in model registry documentation (#18038, @EddieMG)

Small bug fixes and documentation updates:

#18349, #18338, #18241, #18319, #18309, #18292, #18280, #18239, #18236, #17786, #18003, #17970, #17898, #17765, #17667, @serena-ruan; #18346, #17882, @dbrx-euirim; #18306, #18208, #18165, #18110, #18109, #18108, #18107, #18105, #18104, #18100, #18099, #18155, #18079, #18082, #18078, #18077, #18083, #18030, #18001, #17999, #17712, #17785, #17756, #17729, #17731, #17733, @daniellok-db; #18339, #18291, #18222, #18210, #18124, #18101, #18054, #18053, #18007, #17922, #17823, #17822, #17805, #17789, #17750, #17752, #17760, #17758, #17688, #17689, #17693, #17675, #17673, #17656, #17674, @harupy; #18331, #18308, #18303, #18146, @smoorjani; #18315, #18279, #18310, #18187, #18225, #18277, #18193, #18223, #18209, #18200, #18178, #17574, #18021, #18006, #17944, @B-Step62; #18290, #17946, #17627, @bbqiu; #18274, @Ninja3047; #18204, #17868, #17866, #17833, #17826, #17835, @TomeHirata; #18273, #18043, #17928, #17931, #17936, #17937, @dbczumar; #18185, #18180, #18174, #18170, #18167, #18164, #18168, #18166, #18162, #18160, #18159, #18157, #18156, #18154, #18148, #18145, #18135, #18143, #18142, #18139, #18132, #18130, #18119, #18117, #18115, #18102, #18075, #18046, #18062, #18042, #18051, #18036, #18027, #18014, #18011, #18009, #18004, #17903, #18000, #18002, #17973, #17993, #17989, #17984, #17968, #17966, #17967, #17962, #17977, #17976, #17972, #17965, #17964, #17963, #17969, #17971, #17939, #17926, #17924, #17915, #17911, #17912, #17904, #17902, #17900, #17897, #17892, #17889, #17888, #17885, #17884, #17878, #17874, #17873, #17871, #17870, #17865, #17860, #17861, #17859, #17857, #17856, #17854, #17853, #17851, #17849, #17850, #17847, #17845, #17846, #17844, #17843, #17842, #17838, #17836, #17834, #17831, #17824, #17828, #17819, #17825, #17817, #17821, #17809, #17807, #17808, #17803, #17800, #17799, #17797, #17793, #17790, #17772, #17771, #17769, #17770, #17753, #17762, #17747, #17749, #17745, #17740, #17734, #17732, #17726, #17723, #17722, #17721, #17719, #17720, #17718, #17716, #17713, #17715, #17710, #17709, #17708, #17707, #17705, #17697, #17701, #17698, #17696, #17695, @copilot-swe-agent; #18151, #18153, #17983, #18040, #17981, #17841, #17818, #17776, #17781, @BenWilson2; #18068, @alkispoly-db; #18133, @kevin-lyn; #17105, #17717, @joelrobin18; #17879, @lkuo; #17996, #17945, #17913, @WeichenXu123

## 3.5.0rc0 (2025-10-08)

MLflow 3.5.0rc0 includes several major features and improvements

Major new features:

- 🤖 **Tracing support for Claude Code SDK**: MLflow now provides a tracing integration for both the Claude Code CLI and SDK! Configure the autologging integration to track your prompts, Claude's responses, tool calls, and more. Check out this [doc page](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/claude_code/) to get started. (#18022, @smoorjani)
- ✨ **Improved UI homepage**: The MLflow UI's homepage has been updated to help you get started with more of our latest features. This page will be updated regularly moving forward, allowing you to get more in-product guidance.
- 🗂️ **Evaluation datasets UI integration**: In MLflow 3.4.0, we released backend support for creating evaluation datasets for GenAI applications. In this release, we've added a new tab to the MLflow Experiment UI, allowing you to create, manage, and export traces to your datasets without having to write a line of code.
- 🧮 **GEPA support for prompt optimization**: MLflow's prompt optimization feature now supports the [GEPA algorithm](https://dspy.ai/api/optimizers/GEPA/overview/), allowing you to achieve higher performing prompts with less rollouts. For instructions on how to get started with prompt optimization, visit this [doc page](https://mlflow.org/docs/latest/genai/prompt-registry/optimize-prompts/)!
- 🔐 **Security middleware layer for tracking server**: MLflow now ships with a security middleware layer by default, allowing you to protect against DNS rebinding, CORS attacks, and more. Read the documentation [here](https://mlflow.org/docs/latest/self-hosting/security/network/) to learn how to configure these options.

Stay tuned for the full release, which will be packed with more features and bugfixes.

To try out this release candidate, please run:

`pip install mlflow==3.5.0rc0`

## 3.4.0rc0 (2025-09-11)

MLflow 3.4.0rc0 includes several major features and improvements

### Major New Features

- 📊 **OpenTelemetry Metrics Export**: MLflow now exports span-level statistics as OpenTelemetry metrics, providing enhanced observability and monitoring capabilities for traced applications. (#17325, @dbczumar)
- 🤖 **MCP Server Integration**: Introducing the Model Context Protocol (MCP) server for MLflow, enabling AI assistants and LLMs to interact with MLflow programmatically. (#17122, @harupy)
- 🧑‍⚖️ **Custom Judges API**: New `make_judge` API enables creation of custom evaluation judges for assessing LLM outputs with domain-specific criteria. (#17647, @BenWilson2, @dbczumar, @alkispoly-db, @smoorjani)
- 📈 **Correlations Backend**: Implemented backend infrastructure for storing and computing correlations between experiment metrics using NPMI (Normalized Pointwise Mutual Information). (#17309, #17368, @BenWilson2)
- 🗂️ **Evaluation Datasets**: MLflow now supports storing and versioning evaluation datasets directly within experiments for reproducible model assessment. (#17447, @BenWilson2)
- 🔗 **Databricks Backend for MLflow Server**: MLflow server can now use Databricks as a backend, enabling seamless integration with Databricks workspaces. (#17411, @nsthorat)
- 🤖 **Claude Autologging**: Automatic tracing support for Claude AI interactions, capturing conversations and model responses. (#17305, @smoorjani)
- 🌊 **Strands Agent Tracing**: Added comprehensive tracing support for Strands agents, including automatic instrumentation for agent workflows and interactions. (#17151, @joelrobin18)
- 🧪 **Experiment Types in UI**: MLflow now introduces experiment types, helping reduce clutter between classic ML/DL and GenAI features. MLflow auto-detects the type, but you can easily adjust it via a selector next to the experiment name. (#17605, @daniellok-db)

Features:

- [Evaluation] Add ability to pass tags via dataframe in mlflow.genai.evaluate (#17549, @smoorjani)
- [Evaluation] Add custom judge model support for Safety and RetrievalRelevance builtin scorers (#17526, @dbrx-euirim)
- [Tracing] Add AI commands as MCP prompts for LLM interaction (#17608, @nsthorat)
- [Tracing] Add MLFLOW_ENABLE_OTLP_EXPORTER environment variable (#17505, @dbczumar)
- [Tracing] Support OTel and MLflow dual export (#17187, @dbczumar)
- [Tracing] Make set_destination use ContextVar for thread safety (#17219, @B-Step62)
- [CLI] Add MLflow commands CLI for exposing prompt commands to LLMs (#17530, @nsthorat)
- [CLI] Add 'mlflow runs link-traces' command (#17444, @nsthorat)
- [CLI] Add 'mlflow runs create' command for programmatic run creation (#17417, @nsthorat)
- [CLI] Add MLflow traces CLI command with comprehensive search and management capabilities (#17302, @nsthorat)
- [CLI] Add --env-file flag to all MLflow CLI commands (#17509, @nsthorat)
- [Tracking] Backend for storing scorers in MLflow experiments (#17090, @WeichenXu123)
- [Model Registry] Allow cross-workspace copying of model versions between WMR and UC (#17458, @arpitjasa-db)
- [Models] Add automatic Git-based model versioning for GenAI applications (#17076, @harupy)
- [Models] Improve WheeledModel.\_download_wheels safety (#17004, @serena-ruan)
- [Projects] Support resume run for Optuna hyperparameter optimization (#17191, @lu-wang-dl)
- [Scoring] Add MLFLOW_DEPLOYMENT_CLIENT_HTTP_REQUEST_TIMEOUT environment variable (#17252, @dbczumar)
- [UI] Add ability to hide/unhide all finished runs in Chart view (#17143, @joelrobin18)
- [Telemetry] Add MLflow OSS telemetry for invoke_custom_judge_model (#17585, @dbrx-euirim)

Bug fixes:

- [Evaluation] Implement DSPy LM interface for default Databricks model serving (#17672, @smoorjani)
- [Evaluation] Fix aggregations incorrectly applied to legacy scorer interface (#17596, @BenWilson2)
- [Evaluation] Add Unity Catalog table source support for mlflow.evaluate (#17546, @BenWilson2)
- [Evaluation] Fix custom prompt judge encoding issues with custom judge models (#17584, @dbrx-euirim)
- [Tracking] Fix OpenAI autolog to properly reconstruct Response objects from streaming events (#17535, @WeichenXu123)
- [Tracking] Add basic authentication support in TypeScript SDK (#17436, @kevin-lyn)
- [Tracking] Update scorer endpoints to v3.0 API specification (#17409, @WeichenXu123)
- [Tracking] Fix scorer status handling in MLflow tracking backend (#17379, @WeichenXu123)
- [Tracking] Fix missing source-run information in UI (#16682, @WeichenXu123)
- [Scoring] Fix spark_udf to always use stdin_serve for model serving (#17580, @WeichenXu123)
- [Scoring] Fix a bug with Spark UDF usage of uv as an environment manager (#17489, @WeichenXu123)
- [Model Registry] Extract source workspace ID from run_link during model version migration (#17600, @arpitjasa-db)
- [Models] Improve security by reducing write permissions in temporary directory creation (#17544, @BenWilson2)
- [Server-infra] Fix --env-file flag compatibility with --dev mode (#17615, @nsthorat)
- [Server-infra] Fix basic authentication with Uvicorn server (#17523, @kevin-lyn)
- [UI] Fix experiment comparison functionality in UI (#17550, @Flametaa)
- [UI] Fix compareExperimentsSearch route definitions (#17459, @WeichenXu123)

Documentation updates:

- [Docs] Add clarification for trace requirements in scorers documentation (#17542, @BenWilson2)
- [Docs] Add documentation for Claude code autotracing (#17521, @smoorjani)
- [Docs] Remove experimental status message for MPU/MPD features (#17486, @BenWilson2)
- [Docs] Remove problematic pages from documentation (#17453, @BenWilson2)
- [Docs] Add documentation for updating signatures on Databricks registered models (#17450, @arpitjasa-db)
- [Docs] Update Scorers API documentation (#17298, @WeichenXu123)
- [Docs] Add comprehensive documentation for scorers (#17258, @B-Step62)

Small bug fixes and documentation updates:

#17655, #17657, #17597, #17545, #17547, @BenWilson2; #17671, @smoorjani; #17668, #17665, #17662, #17661, #17659, #17658, #17653, #17643, #17642, #17636, #17634, #17631, #17628, #17611, #17607, #17588, #17570, #17575, #17564, #17557, #17556, #17555, #17536, #17531, #17524, #17510, #17511, #17499, #17500, #17494, #17493, #17490, #17488, #17478, #17479, #17425, #17471, #17457, #17440, #17403, #17405, #17404, #17402, #17366, #17346, #17344, #17337, #17316, #17313, #17284, #17276, #17235, #17226, #17229, @copilot-swe-agent; #17664, #17654, #17613, #17637, #17633, #17612, #17630, #17616, #17626, #17617, #17610, #17614, #17602, #17538, #17522, #17512, #17508, #17492, #17462, #17475, #17468, #17455, #17338, #17257, #17231, #17214, #17223, #17218, #17216, @harupy; #17635, #17663, #17426, #16870, #17428, #17427, #17441, #17377, @serena-ruan; #17605, #17306, @daniellok-db; #17624, #17578, #17369, #17391, #17072, #17326, #17115, @dbczumar; #17598, #17408, #17353, @nsthorat; #17601, #17553, @dbrx-euirim; #17586, #17587, #17310, #17180, @TomeHirata; #17516, @bbqiu; #17477, #17474, @WeichenXu123; #17449, @raymondzhou-db; #17470, @jacob-danner; #17378, @arpitjasa-db; #17121, @ctaymor; #17351, #17322, @ispoljari; #17292, @dsuhinin; #17287, #17281, #17230, #17245, #17237, @B-Step62

## 3.3.2 (2025-08-27)

MLflow 3.3.2 is a patch release that includes several minor improvements and bugfixes

Features:

- [Evaluation] Add support for dataset name persistence (#17250, @BenWilson2)

Bug fixes:

- [Tracing] Add retry policy support to `_invoke_litellm` for improved reliability (#17394, @dbczumar)
- [UI] fix ui sorting in experiments (#17340, @Flametaa)
- [Serving] Add Databricks Lakebase Resource (#17277, @jennsun)
- [Tracing] Fix set trace tags endpoint (#17362, @daniellok-db)

Documentation updates:

- [Docs] Add docs for package lock (#17395, @BenWilson2)
- [Docs] Fix span processor docs (#17386, @mr-brobot)

Small bug fixes and documentation updates:

#17301, #17299, @B-Step62; #17420, #17421, #17398, #17397, #17349, #17361, #17377, #17359, #17358, #17356, #17261, #17263, #17262, @serena-ruan; #17422, #17310, #17357, @TomeHirata; #17406, @sotagg; #17418, @annzhang-db; #17384, #17376, @daniellok-db

## 3.3.1 (2025-08-20)

MLflow 3.3.1 includes several major features and improvements

Bug fixes:

- [Tracking] Fix `mlflow.genai.datasets` attribute (#17307, @WeichenXu123)
- [UI] Fix tag display as column in experiment overview (#17296, @joelrobin18)
- [Tracing] Fix the slowness of dspy tracing (#17290, @TomeHirata)

Small bug fixes and documentation updates:

#17295, @gunsodo; #17272, @bbqiu

## 3.3.0 (2025-08-19)

MLflow 3.3.0 includes several major features and improvements

### Major new features:

- 🪝 **Model Registry Webhooks**: MLflow now supports [webhooks](https://mlflow.org/docs/latest/ml/webhooks/) for model registry events, enabling automated notifications and integrations with external systems. (#16583, @harupy)
- 🧭 **Agno Tracing Integration**: Added [Agno tracing integration](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/agno/) for enhanced observability of AI agent workflows. (#16995, @joelrobin18)
- 🧪 **GenAI Evaluation in OSS**: MLflow open-sources [the new evaluation capability for LLM applications](https://mlflow.org/docs/latest/genai/eval-monitor/). This suite enables systematic measurement and improvement of LLM application quality, with tight integration into MLflow's observability, feedback collection, and experiment tracking capabilities. (#17161, #17159, @B-Step62)
- 🖥️ **Revamped Trace Table View**: The new trace view in MLflow UI provides a streamlined interface for exploring, filtering, and monitoring traces, with enhanced search capabilities including full-text search across requests.(#17092, @daniellok-db)
- ⚡️ **FastAPI + Uvicorn Server**: MLflow Tracking Server now defaults to FastAPI + Uvicorn for improved performance, while maintaining Flask compatibility. (#17038, @dbczumar)

New features:

- [Tracking] Add a Docker compose file to quickly start a local MLflow server with recommended minimum setup (#17065, @joelrobin18)
- [Tracing] Add `memory` span type for agentic workflows (#17034, @B-Step62)
- [Prompts] Enable custom prompt optimizers in `optimize_prompt` including DSPy support (#17052, @TomeHirata)
- [Model Registry / Prompts] Proper support for the @latest alias (#17146, @B-Step62)
- [Metrics] Allow custom tokenizer encoding in `token_count` function (#16253, @joelrobin18)

Bug fixes:

- [Tracking] Fix Databricks secret scope check to reduce audit log errors (#17166, @harupy)
- [Tracking] Fix Databricks SDK error code mapping in retry logic (#17095, @harupy)
- [Tracking] Fix Databricks secret scope check to reduce error rates (#17166, @harupy)
- [Tracing] Remove API keys from CrewAI traces to prevent credential leakage (#17082, @diy2learn)
- [Tracing] Fix LiteLLM span association issue by making callbacks synchronous (#16982, @B-Step62)
- [Tracing] Fix OpenAI Agents tracing (#17227, @B-Step62)
- [Evaluation] Fix issue with get_label_schema has no attribute (#17163, @smoorjani)
- [Docs] Fix version selector on API Reference page by adding missing CSS class and versions.json generation (#17247, @copilot-swe-agent)

Documentation updates:

- [Docs] Document custom optimizer usage with `optimize_prompt` (#17084, @TomeHirata)
- [Docs] Fix built-in scorer documentation for expectation parameter (#17075, @smoorjani)
- [Docs] Add comprehensive documentation for scorers (#17258, @B-Step62)

Small bug fixes and documentation updates:

#17230, #17264, #17289, #17287, #17265, #17238, #17215, #17224, #17185, #17148, #17193, #17157, #17067, #17033, #17087, #16973, #16875, #16956, #16959, @B-Step62; #17269, @BenWilson2; #17285, #17259, #17260, #17236, #17196, #17169, #17062, #16943, @serena-ruan; #17253, @sotagg; #17212, #17206, #17211, #17207, #17205, #17118, #17177, #17182, #17170, #17153, #17168, #17123, #17136, #17119, #17125, #17088, #17101, #17056, #17077, #17057, #17036, #17018, #17024, #17019, #16883, #16972, #16961, #16968, #16962, #16958, @harupy; #17209, #17202, #17184, #17179, #17174, #17141, #17155, #17145, #17130, #17113, #17110, #17098, #17104, #17100, #17060, #17044, #17032, #17008, #17001, #16994, #16991, #16984, #16976, @copilot-swe-agent; #17069, @hayescode; #17199, #17081, #16928, #16931, @TomeHirata; #17198, @WeichenXu123; #17195, #17192, #17131, #17128, #17124, #17120, #17102, #17093, #16941, @daniellok-db; #17070, #17074, #17073, @dbczumar

## 3.2.0 (2025-08-05)

MLflow 3.2.0 includes several major features and improvements

### Major New Features

- 🧭 **Tracing TypeScript SDK**: MLflow Tracing now supports the [TypeScript SDK](https://github.com/mlflow/mlflow/tree/master/libs/typescript), allowing developers to trace GenAI applications in TypeScript environments. (#16871, @B-Step62)
- 🔗 **Semantic Kernel Tracing**: MLflow now provides [automatic tracing support for Semantic Kernel](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/semantic_kernel/), simplifying trace capture for SK-based workflows. (#16469, @michael-berk)
- 🧪 **Feedback Tracking**: MLflow OSS now natively supports tracking [human feedbacks](https://mlflow.org/docs/latest/genai/assessments/feedback/), [ground truths](https://mlflow.org/docs/latest/genai/assessments/expectations/), LLM judges on traces, providing integrated quality monitoring and feedback management capabilities. (#16743, @BenWilson2)
- 🖥️ **MLflow UI Improvements**: The MLflow UI now features **a redesigned experiment home view** and includes enhancements like pagination on the model page for better usability. (#16464, @frontsideair, #15801, @Flametaa)
- 🔍 **Updated Trace UI**: The Trace UI now has image support when rendering chat messages for OpenAI, Langchain, and Anthropic! Additionally, we're introducing a "summary view" which is a simplified, flat representation of the important spans in a trace. The full detail view is still available in a separate tab.
- 🛡️ **PII Masking in Tracing**: Added support for [masking personally identifiable information (PII) via a custom span post-processor](https://mlflow.org/docs/latest/genai/tracing/observe-with-traces/masking). (#16344, @B-Step62)
- 🐻‍❄️ **Polars Dataset Support**: MLflow now supports [Polars datasets](https://mlflow.org/docs/latest/ml/dataset/#dataset), expanding compatibility with performant DataFrame libraries. (#13006, @AlpAribal)

### 📊 Usage Tracking (New in 3.2.0)

- Starting with version 3.2.0, MLflow will begin collecting anonymized usage data about how core features of the platform are used. This data contains **no sensitive or personally identifiable information**, and users can opt out of data collection at any time. Check [MLflow documentation](https://mlflow.org/docs/latest/community/usage-tracking/) for more details. (#16439, @serena-ruan)

Features:

- [Tracing] Include mlflow-tracing as a dependency of mlflow (#16589, @B-Step62)
- [Tracing] Convert DatabricksRM output to MLflow document format (#16866, @WeichenXu123)
- [Tracing] Add unified token usage tracking for Bedrock LLMs (#16351, @mohammadsubhani)
- [Tracing] Token usage tracking for agent frameworks including Anthropic, Autogen, LlamaIndex etc. (#16251, #16362, #16246, #16258, #16313, #16312, #16340, #16357, #16358, @joelrobin18, #16387, @sanatb187)
- [Tracing] Render multi-modal trace for LangChain (#16799, @B-Step62)
- [Tracing] Support async tracing for Gemini (#16632, @B-Step62)
- [Tracing] Support global sampling for tracing (#16700, @B-Step62)
- [Tracing] ResponsesAgent tracing aggregation (#16787, @bbqiu)
- [Tracing] Add Agent and LLM complete name (#16613, @joelrobin18)
- [Tracking] Allow setting thread-local tracing destination via mlflow.tracing.set_destination (#16859, @WeichenXu123)
- [Tracking] Introduce MLFLOW_DISABLE_SCHEMA_DETAILS environment variable to toggle detailed schema errors (#16631, @NJAHNAVI2907)
- [Tracking] Add support for chat-style prompts with structured output with prompt object (#16341, @harshilprajapati96)
- [Tracking] Add support for responses.parse calls in oai autologger (#16245, @dipakkrishnan)
- [Tracking] Add support for uv as an environment manager in mlflow run (#16274, @isuyyy)
- [Evaluation] Replace guideline_adherence to guidelines (#16856, @smoorjani)
- [Evaluation] Replace Scheduled Scorers API to a Scorer Registration System (#16977, @dbrx-euirim)
- [UI] Add tag filter to the experiments page (#16648, @frontsideair)
- [UI] Add ability to the UI to edit experiment tags (#16614, @frontsideair)
- [UI] Create runs table using selected columns in the experiment view (#16804, @wangh118)
- [Scoring] Make spark_udf support 'uv' env manager (#16292, @WeichenXu123)

Bug fixes:

- [Tracking / UI] Add missing default headers and replace absolute URLs in new browser client requests (GraphQL & logged models) (#16840, @danilopeixoto)
- [Tracking] Fix tracking_uri positional argument bug in artifact repositories (#16878, @copilot-swe-agent)
- [Models] Fix UnionType support for Python 3.10 style union syntax (#16882, @harupy)
- [Tracing / Tracking] Fix OpenAI autolog Pydantic validation for enum values (#16862, @mohammadsubhani)
- [Tracking] Fix tracing for Anthropic and Langchain combination (#15151, @maver1ck)
- [Models] Fix OpenAI multimodal message logging support (#16795, @mohammadsubhani)
- [Tracing] Avoid using nested threading for Azure Databricks trace export (#16733, @TomeHirata)
- [Evaluation] Bug fix: Databricks GenAI evaluation dataset source returns string, instead of DatasetSource instance (#16712, @dbczumar)
- [Models] Fix `get_model_info` to provide logged model info (#16713, @harupy)
- [Evaluation] Fix serialization and deserialization for python scorers (#16688, @connorchenn)
- [UI] Fix GraphQL handler erroring on NaN metric values (#16628, @daniellok-db)
- [UI] Add back video artifact preview (#16620, @daniellok-db)
- [Tracing] Proper chat message reconstruction from OAI streaming response (#16519, @B-Step62)
- [Tracing] Convert trace column in search_traces() response to JSON string (#16523, @B-Step62)
- [Evaluation] Fix mlflow.evaluate crashes in \_get_binary_classifier_metrics due to … (#16485, @mohammadsubhani)
- [Evaluation] Fix trace detection logic for `mlflow.genai.evaluate` (#16932, @B-Step62)
- [Evaluation] Enable to use make_genai_metric_from_prompt for mlflow.evaluate (#16960, @TomeHirata)
- [Models] Add explicit encoding for decoding streaming Responses (#16855, @aravind-segu)
- [Tracking] Prevent from tracing DSPy model API keys (#17021, @czyzby)
- [Tracking] Fix pytorch datetime issue (#17030, @serena-ruan)
- [Tracking] Fix predict with pre-releases (#16998, @serena-ruan)

Documentation updates:

- [Docs] Overhaul of top level version management GenAI docs (#16728, @BenWilson2)
- [Docs] Fix Additional GenAI Docs pages (#16691, @BenWilson2)
- [Docs] Update the docs selector dropdown (#16280, @BenWilson2)
- [Docs] Update docs font sizing and link coloring (#16281, @BenWilson2)
- [Docs] Fix typo in model deployment page (#16999, @premkiran-o7)

Small bug fixes and documentation updates:

#17003, #17049, #17035, #17026, #16981, #16971, #16953, #16930, #16917, #16738, #16717, #16693, #16694, #16684, #16678, #16656, #16513, #16459, #16277, #16276, #16275, #16170, #16217, @serena-ruan; #16927, #16915, #16913, #16911, #16909, #16889, #16727, #16600, #16543, #16551, #16526, #16533, #16535, #16531, #16472, #16392, #16389, #16385, #16376, #16369, #16367, #16321, #16311, #16307, #16273, #16268, #16265, #16112, #16243, #16231, #16226, #16221, #16196, @copilot-swe-agent; #17050, #17048, #16955, #16894, #16885, #16860, #16841, #16835, #16801, #16701, @daniellok-db; #16898, #16881, #16858, #16735, #16823, #16814, #16647, #16750, #16809, #16794, #16793, #16789, #16780, #16770, #16773, #16771, #16772, #16768, #16752, #16754, #16751, #16748, #16730, #16729, #16346, #16709, #16704, #16703, #16702, #16658, #16662, #16645, #16639, #16640, #16626, #16572, #16566, #16565, #16563, #16561, #16559, #16544, #16539, #16520, #16508, #16505, #16494, #16495, #16491, #16487, #16482, #16473, #16465, #16456, #16458, #16394, #16445, #16433, #16434, #16413, #16417, #16416, #16414, #16415, #16378, #16350, #16323, #15788, #16263, #16256, #16237, #16234, #16219, #16216, #16207, #16199, #16192, #16705, @harupy; #17047, #17017, #17005, #16989, #16952, #16951, #16903, #16900, #16755, #16762, #16757, #15860, #16661, #16630, #16657, #16605, #16602, #16568, #16569, #16553, #16345, #16454, #16489, #16486, #16438, #16266, #16382, #16381, #16303, @B-Step62; #17028, #17027, #17020, @he7d3r; #16969, #16957, #16852, #16829, #16816, #16808, #16775, #16807, #16806, #16624, #16524, #16410, #16403, @TomeHirata; #16987, @wangh118; #16760, #16761, #16736, #16737, #16699, #16718, #16663, #16676, #16574, #16477, #16552, #16527, #16515, #16452, #16210, #16204, #16610, @frontsideair; #16723, #16124, @AveshCSingh; #16744, @BenWilson2; #16683, @dsuhinin; #16877, #16502, @bbqiu; #16619, @AchimGaedkeLynker; #16595, @Aiden-Jeon; #16480, #16479, @shushantrishav; #16398, #16331, #16328, #16329, #16293, @WeichenXu123

## 3.1.4 (2025-07-23)

MLflow 3.1.4 includes several major features and improvements

Small bug fixes and documentation updates:

#16835, #16820, @daniellok-db

## 3.1.3 (2025-07-22)

MLflow 3.1.3 includes several major features and improvements

Features:

- [Artifacts / Tracking] Do not copy file permissions when logging artifacts to local artifact repo (#16642, @connortann)
- [Tracking] Add support for OpenAI ChatCompletions parse method (#16493, @harupy)

Bug fixes:

- [Deployments] Propagate `MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT` to databricks-sdk (#16783, @bbqiu)
- [Model Registry] Fix issue with search_registered_models with Databricks UC backend not supporting filter_string (#16766, @BenWilson2)
- [Evaluation] Bug fix: Databricks GenAI evaluation dataset source returns string, instead of DatasetSource instance (#16712, @dbczumar)
- [Tracking] Fix the position of added tracking_uri param to artifact store implementations (#16653, @BenWilson2)

Small bug fixes and documentation updates:

#16786, #16692, @daniellok-db; #16594, @ngoduykhanh; #16475, @harupy

## 3.1.2 (2025-07-08)

MLflow 3.1.2 is a patch release that includes several bug fixes.

Bug fixes:

- [Tracking] Fix `download_artifacts` ignoring `tracking_uri` parameter (#16461, @harupy)
- [Models] Fix event type for ResponsesAgent error (#16427, @bbqiu)
- [Models] Remove falsey chat conversion for LangGraph models (#16601, @B-Step62)
- [Tracing] Use empty Resource when instantiating OTel provider to fix LiteLLM tracing issue (#16590, @B-Step62)

Small fixes and documentation updates:

#16568, #16454, #16617, #16605, #16569, #16553, #16625, @B-Step62; #16571, #16552, #16452, #16395, #16446, #16420, #16447, #16554, #16515, @frontsideair; #16558, #16443, #16457, @16442, #16449, @harupy; #16509, #16512, #16524, #16514, #16607, @TomeHirata; #16541, @copilot-swe-agent; #16427, @bbqiu; #16573, @daniellok-db; #16470, #16281, @BenWilson2

## 3.1.1 (2025-06-25)

MLflow 3.1.1 includes several major features and improvements

Features:

- [Model Registry / Sqlalchemy] Increase prompt text limit from 5K to 100K (#16377, @harupy)
- [Tracking] Support pagination in get-history of FileStore and SqlAlchemyStore (#16325, @TomeHirata)

Bug fixes:

- [Artifacts] Support downloading logged model artifacts (#16356, @TomeHirata)
- [Models] Fix bedrock provider, configured inference profile compatibility (#15604, @lloydhamilton)
- [Tracking] Specify attribute.run_id when search_traces filters by run_id (#16295, @artjen)
- [Tracking] Fix graphql batching attacks (#16227, @serena-ruan)
- [Model Registry] Make the chunk size configurable in DatabricksSDKModelsArtifactRepository (#16247, @TomeHirata)

Documentation updates:

- [Docs] Move the Lighthouse main signup page to GenAI (#16404, @BenWilson2)
- [Docs] [DOC-FIX] Dspy doc fix (#16397, @joelrobin18)
- [Docs] Fix(docs): Resolve self-referencing 'Next' link on GenAI Tracing overview page (#16334, @mohammadsubhani)
- [Docs] Update the docs selector dropdown (#16280, @BenWilson2)
- [Docs] Update utm_source for source tracking to signup URL (#16316, @BenWilson2)
- [Docs] Fix footer rendering in docs for light mode display (#16214, @BenWilson2)

Small bug fixes and documentation updates:

#16261, @rohitarun-db; #16411, #16352, #16327, #16324, #16279, #16193, #16197, @harupy; #16409, #16348, #16347, #16290, #16286, #16283, #16271, #16223, @TomeHirata; #16326, @mohammadsubhani; #16364, @BenWilson2; #16308, #16218, @serena-ruan; #16262, @raymondzhou-db; #16191, @copilot-swe-agent; #16212, @B-Step62; #16208, @frontsideair; #16205, #16200, #16198, @daniellok-db

## 3.0.1 (2025-06-25)

MLflow 3.0.1 includes several major features and improvements

Features:

- [Model Registry / Sqlalchemy] Increase prompt text limit from 5K to 100K (#16377, @harupy)

Bug fixes:

- [Models] Fix bedrock provider, configured inference profile compatibility (#15604, @lloydhamilton)

Small bug fixes and documentation updates:

#16364, @BenWilson2; #16347, @TomeHirata; #16279, #15835, @harupy; #16182, @B-Step62

## 3.1 (2025-06-11)

MLflow 3 includes several major features and improvements

Features:

- [Tracking] MLflow 3.0 (#13211, @harupy)
- [Prompts] Add Custom Prompt Judges to `mlflow[databricks]` (#16097, @dbrx-euirim)
- [Artifacts / Model Registry / Tracking] Package model environment when registering model (#15783, @qyc)
- [Tracking] Add `MlflowSparkStudy` (#15418, @lu-wang-dl)
- [Scoring] Make `spark_udf` support DBConnect + DBR 15.4 / DBR dedicated cluster (#15968, @WeichenXu123)
- [Tracking] Lock model dependencies when logging a model using `uv` (#15875, @harupy)
- [Model Registry] Introduce `mlflow.genai.optimize_prompt` to optimize prompts (#15861, @TomeHirata)
- [Tracing] Support custom request/response preview (#15919, @B-Step62)
- [Tracking] Add integration for AutoGen > 0.4 (#14729, @TomeHirata)
- [Tracking] Support token tracking for OpenAI (#15870, @B-Step62)
- [Tracking] Support tracing `ResponsesAgent.predict_stream` (#15762, @bbqiu)
- [Tracking] Introduce client and fluent APIs for `LogLoggedModelParams` (#15717, @artjen)
- [Models] Support `predict_stream` in DSPy flavor (#15678, @TomeHirata)
- [Tracking] Record notebook and git metadata in trace metadata (#15650, @B-Step62)
- [Model Registry] Added `search_prompts` function to list all the prompts registered (#15445, @joelrobin18)
- [Models] Support compression for pyfunc log model (#14700, @antbbn)
- [Gateway] Add support for Gemini in AI Gateway (#15069, @joelrobin18)
- [Tracing] PydanticAI Autologging (#15553, @joelrobin18)
- [Tracking] Support setting databricks auth profile by `DATABRICKS_CONFIG_PROFILE` environment variable. (#15587, @WeichenXu123)
- [Tracking] create mlflow tracing for `smolagents` (#15574, @y-okt)
- [Artifacts / UI] Support for video artifacts (#15518, @joelrobin18)
- [Model Registry] Add `allow_missing` parameter in `load_prompt` (#15371, @joelrobin18)
- [Tracking] Emit a warning for `mlflow.get_artifact_uri()` usage outside active run (#12902, @Shashank1202)

Bug fixes:

- [GenAI] Add Databricks App resource (#15867, @aravind-segu)
- [Tracking] Support json-string for inputs/expectations column in Spark Dataframe (#16011, @B-Step62)
- [Tracking] Avoid generating traces from scorers during evaluation (#16004, @B-Step62)
- [GenAI] Allow multi inputs module in DSPy (#15859, @TomeHirata)
- [Tracking] Improve error handling if tracking URI is not set when running `mlflow gc` (#11773, @oleg-z)
- [Tracking] Trace search: Avoid spawning threads for span fetching if `include_spans=False` (#15634, @dbczumar)
- [Tracking] Fix `global_guideline_adherence` (#15572, @artjen)
- [Model Registry] Log `Resources` from `SystemAuthPolicy` in `CreateModelVersion` (#15485, @aravind-segu)
- [Models] `ResponsesAgent` interface update (#15601, #15741, @bbqiu)

Breaking changes:

- [Tracking] Move prompt registry APIs under `mlflow.genai.prompts` namespace (#16174, @B-Step62)
- [Model Registry] Default URI to databricks-uc when tracking URI is databricks & registry URI is unspecified (#16135, @dbczumar)
- [Tracking] Do not log SHAP explainer in `mlflow.evaluate` (#15827, @harupy)
- [Tracking] Update DataFrame schema returned from `mlflow.search_trace()` to be V3 format (#15643, @B-Step62)

Documentation updates:

- [Docs] Documentation revamp for MLflow 3.0 (#15954, @harupy)
- [Docs] Add Prompt Optimization Document Page (#15958, @TomeHirata)
- [Docs] Redesign API reference page (#15811, @besirovic)
- [Docs] MLflow 3 breaking changes list (#15716, @WeichenXu123)
- [Docs] Update Lighthouse signup and signin links (#15740, @BenWilson2)
- [Docs] Document models:/ URIs explicitly in OSS MLflow docs (#15727, @WeichenXu123)
- [Docs] Spark UDF Doc update (#15586, @WeichenXu123)

Small bug fixes and documentation updates:

#16193, #16192, #16171, #16119, #16036, #16130, #16081, #16101, #16047, #16086, #16077, #16045, #16065, #16067, #16063, #16061, #16058, #16050, #16043, #16034, #16033, #15966, #16025, #16015, #16002, #15970, #16001, #15999, #15942, #15960, #15955, #15951, #15939, #15885, #15883, #15890, #15887, #15874, #15869, #15846, #15845, #15826, #15834, #15822, #15830, #15796, #15821, #15818, #15817, #15805, #15804, #15798, #15793, #15797, #15782, #15775, #15772, #15790, #15773, #15776, #15756, #15767, #15766, #15765, #15746, #15747, #15748, #15751, #15743, #15731, #15720, #15722, #15670, #15614, #15715, #15677, #15708, #15673, #15680, #15686, #15671, #15657, #15669, #15664, #15675, #15667, #15666, #15668, #15651, #15649, #15647, #15640, #15638, #15630, #15627, #15624, #15622, #15558, #15610, #15577, #15575, #15545, #15576, #15559, #15563, #15555, #15557, #15548, #15551, #15547, #15542, #15536, #15524, #15531, #15525, #15520, #15521, #15502, #15499, #15442, #15426, #15315, #15392, #15397, #15399, #15394, #15358, #15352, #15349, #15328, #15336, #15335, @harupy; #16196, #16191, #16093, #16114, #16080, #16088, #16053, #15856, #16039, #15987, #16009, #16014, #16007, #15996, #15993, #15991, #15989, #15978, #15839, #15953, #15934, #15929, #15926, #15909, #15900, #15893, #15889, #15881, #15879, #15877, #15865, #15863, #15854, #15852, #15848, @copilot-swe-agent; #16178, #16153, #16155, #15823, #15754, #15794, #15800, #15799, #15615, #15777, #15726, #15752, #15745, #15753, #15738, #15681, #15684, #15682, #15702, #15679, #15623, #15645, #15612, #15533, #15607, #15522, @serena-ruan; #16177, #16167, #16168, #16166, #16152, #16144, #15920, #16134, #16128, #16098, #16059, #16024, #15974, #15917, #15676, #15750, @dbczumar; #16162, #16161, #16137, #16126, #16127, #16099, #16074, #16041, #16040, #16010, #15945, #15697, #15588, #15602, #15581, @rohitarun-db; #16150, #15984, #16125, #16102, #16062, #16060, #15986, #15985, #15983, #15982, #15980, #15763, @smoorjani; #16160, #16149, #16103, #15538, #16055, #16054, #16048, #16012, #16029, #16003, #15940, #15956, #15950, #15906, #15922, #15932, #15930, #15905, #15910, #15902, #15901, #15840, #15896, #15898, #15895, #15850, #15833, #15824, #15819, #15816, #15806, #15803, #15795, #15759, #15791, #15792, #15774, #15769, #15768, #15770, #15755, #15771, #15737, #15690, #15733, #15730, #15687, #15660, #15735, #15688, #15705, #15590, #15663, #15665, #15658, #15594, #15620, #15644, #15648, #15605, #15639, #15642, #15619, #15618, #15611, #15597, #15589, #15580, #15593, #15437, #15584, #15582, #15448, #15351, #15317, #15353, #15320, #15319, @B-Step62; #16151, #16142, #16111, #16106, #16051, #16046, #16044, #15971, #15957, #15810, #15749, #15706, #15683, #15728, #15732, #15707, #15621, #15567, #15566, #15523, #15479, #15404, #15400, #15378, @TomeHirata; #16026, #16072, @AveshCSingh; #15967, @euirim; #15884, #15924, #15395, #15393, #15390, @daniellok-db; #15786, @rahuja23; #15734, @lhrotk; #15809, #15739, #15695, #15654, #15694, #15655, #15653, #15608, #15543, #15573, @dhruyads; #15596, @mrharishkumar; #15742, #15723, #15633, #15606, @ShaylanDias; #15703, #15637, #15613, #15473, @joelrobin18; #15636, #15659, #15616, #15617, @raymondzhou-db; #15674, #15598, #15357, #15586, @WeichenXu123; #15691, @artjen; #15698, @prithvikannan; #15631, @hubertzub-db; #15569, @Anand1923; #15578, @y-okt; #14790, @singh-kristian; #14129, @jamblejoe; #15552, @BenWilson2; #14197, @clarachristiansen; #15505, @Conor0Callaghan; #15509, @tr33k; #15507, @vzamboulingame; #15459, @UnMelow; #13991, @abhishekpawar1060; #12161, @zhouyou9505; #15293, @tornikeo

## 2.x

[changelogs/v2.x.md](changelogs/v2.x.md)

## 1.x

[changelogs/v1.x.md](changelogs/v1.x.md)

## 0.x

[changelogs/v0.x.md](changelogs/v0.x.md)
