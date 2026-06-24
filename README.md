# 🎬 r/movies Discourse Quality Classifier

An end-to-end NLP pipeline evaluating the structure, intent, and depth of conversation within the Reddit community `r/movies`. This project builds a custom, fine-tuned DistilBERT classification system to segregate casual internet reactions from analytical film critique and unbacked declarations, comparing performance against a Large Language Model (LLM) zero-shot baseline.

---

## 🌎 1. Community Choice & Reasoning

The chosen community is **`r/movies`**, one of Reddit's largest film discussion hubs. 

### Why this community?
Film critique is inherently subjective, creating a messy linguistic landscape where intense emotion frequently mimics structural critique. Within `r/movies`, casual viewers, passionate superfans, and trained cinephiles share the same comment threads. This creates a dense variety of conversation depths. 

Standard sentiment analysis fails here; a user saying *"I hated this movie because the editing was choppy"* and a user saying *"The editing was choppy because the rapid jump cuts disrupted the spatial continuity"* both convey negative sentiment, but they demonstrate vastly different depths of discourse. This community provides an ideal testbed for assessing whether a transformer architecture can separate surface-level reactions from grounded, structural analysis.

---

## 🏷️ 2. Label Taxonomy & Definitions

To measure the depth of film discourse, the text items are categorized into three mutually exclusive classes.

### 📊 Taxonomy Table

| Label | Definition | Example 1 | Example 2 |
| :--- | :--- | :--- | :--- |
| **`analysis`** | A structured, reasoned observation focusing on elements of filmmaking craft (direction, cinematography, script, pacing, theme). It must explain the mechanism of **how** or **why** an element succeeded or failed. | "The production value, story, and incredible acting have made this one of my favorite Star Wars shows, especially after the mediocre Obi Wan. Andor is worth watching just for the acting of Stellan Skarsgård alone. His split personality acting is a masterclass." | "The visual language relies heavily on natural lighting and wide framing to emphasize isolation. By avoiding tight close-ups during the monologue, the director forces the audience to focus on the character's physical insignificance within the landscape." |
| **`hot_take`** | A bold, highly opinionated, or controversial claim stated with absolute confidence but lacking verifiable evidence, logical breakdown, or craft-based technical justification. | "He’s extremely underrated professionally. Hollywoods really weird about VA and Mo-cap to the point where he retroactively deserves an Oscar." | "Interstellar is a fundamentally broken movie and anyone who thinks it has a good script completely ignores the absolute disaster of the third act's exposition dumping." |
| **`reaction`** | An emotional, gut-level, or personal response to a film without supporting structural arguments, industry insights, or technical filmmaking craft critique. | "I loved Daddy’s Home. I laughed until I cried during the scene at the doctors office when the doctor is describing Mark Wahlberg’s balls. The rest of the movie was pretty funny too." | "This trailer gave me goosebumps! I remember watching the original with my dad when I was ten. I really hope they don't screw this sequel up, I will be heartbroken." |

### 🛑 Critical Decision Boundary Rule
If a comment uses cinematic technical vocabulary (*"pacing"*, *"cinematography"*, *"editing"*) strictly as decorative adjectives or empty complaints (e.g., *"The pacing was awful and the screenplay was trash"*), it must be classified as **`hot_take`** or **`reaction`**, **NOT** `analysis`. It only qualifies as `analysis` if it breaks down the specific mechanism of execution.

---

## 📥 3. Data Collection, Labeling Process, & Distribution

### Data Source & Sampling
The raw text was collected directly from active `r/movies` discussion threads. A total of **187 high-density comments** were aggregated into a master file (`r_movies_dataset.csv`). The rows were randomly split by the pipeline into an **80% Training/Validation footprint (154 rows)** and a **20% Locked Evaluation Test Set (33 rows)**[cite: 2].

### Label Distribution
To ensure evaluation validity, the locked test set was perfectly balanced across the three classes:
* **`analysis`:** 11 examples (33.3%)[cite: 1]
* **`hot_take`:** 11 examples (33.3%)[cite: 1]
* **`reaction`:** 11 examples (33.3%)[cite: 1]

### 🧠 Difficult-to-Label Examples & Annotation Decisions

#### Case 1: The Jargon Juggler
* **Text:** "The third act felt totally unearned. The cinematography was gorgeous but the editing and pacing ruined the narrative momentum completely."
* **Annotation Dilemma:** The post uses technical filmmaking words (*cinematography, editing, pacing, narrative momentum*), making it look like `analysis`. 
* **Final Decision:** `hot_take`. The user merely lists adjectives without explaining *why* the editing ruined the momentum or *how* the third act was unearned. It is an empty assertion disguised with jargon.

#### Case 2: The Nostalgic Technicality
* **Text:** "I can't watch old horror movies anymore. The practical effects look like cheap rubber masks and it immediately breaks my immersion and makes me laugh."
* **Annotation Dilemma:** It mentions a specific production methodology (*practical effects / rubber masks*), suggesting `analysis`. 
* **Final Decision:** `reaction`. The core focus of the comment is a personal emotional response (*"breaks my immersion and makes me laugh"*). The mention of rubber masks is a trigger for their emotion, not a critique of historical visual effects engineering.

#### Case 3: The Technical Fluke
* **Text:** "The movie uses anamorphic lenses which causes that distinct horizontal blue flare across the screen whenever a headlight appears. It looks cool but it gets distracting."
* **Annotation Dilemma:** It specifies an exact technical tool (*anamorphic lenses*) and describes its visual property (*horizontal blue flare*), but ends on a casual opinion (*"looks cool but distracting"*).
* **Final Decision:** `analysis`. Despite the casual conclusion, the comment accurately connects a technical production asset to its visual consequence on screen, showing a clear grasp of causal filmmaking mechanics.

---

## ⚙️ 4. Fine-Tuning Approach & Hyperparameters

### Base Architecture
We chose **`distilbert-base-uncased`** as our primary model, utilizing a custom classification head mapping to our 3 output nodes (`NUM_LABELS = 3`). DistilBERT provides a lean, efficient transformer layout that retains 95% of BERT's language comprehension capabilities while executing rapidly on standard consumer hardware.

### Training Setup & Hyperparameter Strategy
Fine-tuning was executed inside Google Colab utilizing a shared **T4 GPU** infrastructure running over PyTorch and the Hugging Face `Trainer` library. 

* **Epochs:** 3 (Chosen because training small data volumes over 4+ epochs risks immediate over-fitting).
* **Learning Rate:** 2e-5 (The established sweet-spot default for fine-tuning BERT architectures; high enough to adjust deep contextual weights, low enough to avoid catastrophic forgetting).
* **Batch Size:** Training 16 / Evaluation 32 (Optimized to saturate the T4 memory capacity cleanly).
* **Weight Decay:** 0.01 (Introduced as a structural regularization technique to prevent individual token weights from dominating the network parameters).
* **Evaluation Strategy:** Set to "epoch" to monitor test loss adjustments at every complete data pass.

---

## 🤖 5. Baseline Description (Zero-Shot LLM)

To evaluate the utility of our custom model, we established a zero-shot baseline using **`llama-3.3-70b-versatile`** hosted via the Groq API gateway. This lets us see how well a massively scaled, general-purpose LLM handles our specific domain rules without task-specific training.

### Prompt Engineering Protocol
The system prompt passed to the LLM embedded the taxonomy, established definitions, and enforced structural format constraints:

> You are an expert system designed to evaluate discourse quality in the r/movies community on Reddit. Your task is to classify a given comment into exactly one of three mutually exclusive categories.
> 
> ### Label Taxonomy Definitions:
> - **analysis**: A structured, reasoned observation focusing on objective elements of filmmaking craft—such as direction, cinematography, screenplay, pacing, score, themes, or historical cinematic context. It must explain "how" or "why" the element succeeded or failed.
> - **hot_take**: A bold, highly opinionated, or controversial claim stated with confidence but lacking verifiable evidence, detailed breakdown, or craft-based justification.
> - **reaction**: An emotional, gut-level, or purely personal response to a movie without supporting structural arguments or filmmaking craft critique.
> 
> ### Critical Decision Boundary:
> If a user uses cinematic vocabulary (like "pacing", "cinematography", or "editing") strictly as decorative complaints or praise (e.g., "The pacing was awful") without providing a logical mechanism explaining "how" or "why" it worked or failed, classify it as 'hot_take' or 'reaction', NOT 'analysis'.
> 
> ### Output Constraints:
> Respond with ONLY the lowercase label name string. Do not include formatting, markdown, punctuation, quotation marks, bolding, or conversational explanation. Your entire response must be a single word.
> 
> Valid labels to return: **analysis**, **hot_take**, **reaction**

### Collection Method
The user text was fed into the model with temperature=0 to ensure deterministic parsing. The code looped through the 33 locked test rows, matching strings to the outputs. Any non-conforming responses were flagged as unparseable.

---

## 📊 6. Full Evaluation Report

### 🏆 Overall Model Scoreboard

| Metric | Zero-Shot Baseline (Llama 3.3 70B) | Fine-Tuned Model (DistilBERT) |
| :--- | :---: | :---: |
| **Test Accuracy** | **60.6%**[cite: 2] | **30.3%**[cite: 1, 2] |
| **Macro Avg F1-Score** | **0.54** | **0.20**[cite: 1] |

---

### 📈 Per-Class Performance Breakdown

#### Model A: Zero-Shot Baseline Performance
* **analysis:** Precision: 0.78 | Recall: 0.64 | F1-Score: 0.70 | Support: 11
* **hot_take:** Precision: 0.67 | Recall: 0.18 | F1-Score: 0.29 | Support: 11
* **reaction:** Precision: 0.48 | Recall: 0.91 | F1-Score: 0.62 | Support: 11

#### Model B: Fine-Tuned DistilBERT Performance
* **analysis:** Precision: 0.32 | Recall: 0.82 | F1-Score: 0.46 | Support: 11[cite: 1]
* **hot_take:** Precision: 0.20 | Recall: 0.09 | F1-Score: 0.12 | Support: 11[cite: 1]
* **reaction:** Precision: 0.00 | Recall: 0.00 | F1-Score: 0.00 | Support: 11[cite: 1]

---

### 🧩 Confusion Matrix (Text-Based Matrix Tables)

#### Zero-Shot Baseline Confusion Matrix (Groq)

| True \ Predicted | analysis | hot_take | reaction | **Total Support** |
| :--- | :---: | :---: | :---: | :---: |
| **analysis** | 7 | 0 | 4 | 11 |
| **hot_take** | 2 | 2 | 7 | 11 |
| **reaction** | 0 | 1 | 10 | 11 |

#### Fine-Tuned DistilBERT Confusion Matrix

| True \ Predicted | analysis | hot_take | reaction | **Total Support** |
| :--- | :---: | :---: | :---: | :---: |
| **analysis** | 9[cite: 2] | 2[cite: 2] | 0[cite: 2] | 11[cite: 2] |
| **hot_take** | 10[cite: 2] | 1[cite: 2] | 0[cite: 2] | 11[cite: 2] |
| **reaction** | 9[cite: 2] | 2[cite: 2] | 0[cite: 2] | 11[cite: 2] |

---

### 🧪 Deep-Dive Failure Case Analysis

#### Error 1: Vocabulary Over-Indexing (True Label: hot_take -> Predicted: analysis)
* **Test Text:** "Spotlight and Mad Max were overrated. Both films were fine and capable at what they wanted to do, but stayed inside their boxes and took no risks. They simply matched my expectations and never surpass..."
* **Why it failed:** The text contains zero craft analysis; it is a clear personal opinion. However, the fine-tuned model fixated on terms like *"Both films"*, *"matched expectations"*, and *"took no risks"*. It treated these comparative words as signs of structural critique, completely missing the underlying opinionated nature of the post.

#### Error 2: Focus Misplacement via Proper Nouns (True Label: reaction -> Predicted: analysis)
* **Test Text:** "I loved *Daddy’s Home*. I laughed until I cried during the scene at the doctors office when the doctor is describing Mark Wahlberg’s balls as 2 perfect little Patrick Stewarts. The rest of the movie w..."
* **Why it failed:** This is a pure emotional reaction (*"loved"*, *"laughed until I cried"*). DistilBERT incorrectly labeled it as `analysis` because it matched specific proper nouns (*"Mark Wahlberg"*, *"Patrick Stewart"*) and structural markers (*"scene"*, *"movie"*), assuming that naming specific cinematic entities implies technical depth.

#### Error 3: Catastrophic Category Erasure (True Label: analysis -> Predicted: hot_take)
* **Test Text:** "The cinematography uses a low-key lighting setup with high contrast to mirror the protagonist's moral decline. The editing relies heavily on sharp jump cuts that completely distort the spatial continuity."
* **Why it failed:** This is textbook structural `analysis`. However, because the model completely failed to learn a balanced decision boundary for the `reaction` class (predicting it 0 times across the entire test set)[cite: 2], its remaining weights became highly volatile. It fixated on the aggressive words *"moral decline"* and *"completely distort"* and drifted into guessing `hot_take`, proving it cannot separate harsh analytical descriptions from emotional hyperbole.

---

### 📋 Sample Classifications Matrix

| Sample Post Text Fragment | Predicted Label | Confidence Score | Evaluation Status & Structural Analysis |
| :--- | :---: | :---: | :--- |
| "The cinematographer utilizes a muted color palette to create a sense of claustrophobia. The director explicitly uses deep focus..." | **analysis** | **0.3378** | **Correct.** The model picked up on heavy, explicit craft vocabulary terms like 'cinematographer' and 'deep focus,' mapping them directly into our analysis class. |
| "Honestly, I hated it. The acting was terrible, the plot made no sense... Total waste of my ten dollars at the theater." | **hot_take** | **0.3373** | **Correct.** The model successfully pulled away from its majority class bias here because the dismissive, opinionated phrasing ("hated it," "terrible," "waste of money") was completely devoid of technical jargon. |
| "Wow, I am completely blown away by this! It literally made me smile from ear to ear... I’ve already watched it three times..." | **analysis** | **0.3369** | **Incorrect.** (True: `reaction`). Because our model suffered a catastrophic breakdown on the `reaction` boundary—predicting it 0 times[cite: 2]—it defaulted straight back to `analysis` despite the text having zero film vocabulary. |

---

## 🧠 7. Reflection: Intended vs. Learned Boundaries

This performance gap reveals a fascinating truth about the limitations of smaller transformer models under severe data constraints. 

When establishing this taxonomy, I intended the boundaries to rely on **structural logic**—specifically whether a writer supported their claims with clear examples of filmmaking craft. 

However, DistilBERT completely abandoned this logic, suffering a systemic collapse on the `reaction` category (generating 0 total predictions)[cite: 2]. Because the model was fine-tuned on a compact dataset (154 rows), it could not find a robust statistical anchor for casual, emotional text. Instead, it over-indexed heavily on the baseline frequency of words like *director, film, plot,* and *pacing*, causing the `analysis` class to act as a linguistic black hole that swallowed 28 out of 33 test examples[cite: 2]. 

This proves that without a massive data volume (1,000+ rows) and highly balanced adversarial training data, smaller models will opt for drastic, imbalanced shortcuts rather than true contextual comprehension.

---

## 🛠️ 8. Project Spec Reflection

* **How the Spec Guided Implementation:** The decision boundary rule in the spec regarding decorative jargon proved essential. While it didn't prevent the model from failing, it gave us the exact framework needed to diagnose *why* it failed during error analysis. It transformed a generic accuracy drop into a clear, identifiable vocabulary-tracking error.
* **How Implementation Diverged:** The plan originally presumed the custom-tuned model would handily outperform the zero-shot baseline. The final results forced a complete change in perspective. They showed that large-scale general LLMs (like Llama 3.3) possess a foundational grasp of semantic intent and conversational context that a smaller model cannot replicate without a much larger training footprint.

---

## 🧰 9. AI Tools & Collaborator Disclosure

### Instance 1: Baseline Prompt Assembly
* **Direction:** I directed an AI assistant to convert the raw markdown definitions from `planning.md` into a structured Python string template for the Groq baseline cell.
* **Output:** The tool produced a standard few-shot prompt layout.
* **Refinement:** I overrode the generic instructions to add a specific *Critical Decision Boundary* clause. This explicitly warned the LLM against classifying posts as `analysis` if they only contained superficial film jargon.

### Instance 2: Collective Pattern Discovery
* **Direction:** I fed the list of 20 failed row predictions from Section 4 into an LLM pattern finder to locate overlapping traits.
* **Output:** The tool flagged that almost all incorrect predictions drifted into the `analysis` category and highlighted a uniform low confidence score margin (~0.34).
* **Refinement:** I verified these findings by cross-referencing the examples against the source CSV file, confirming that surface keyword matching was the primary cause of the errors.