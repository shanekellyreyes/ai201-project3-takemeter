# TakeMeter: Project Specification & Planning

## 1. Community Selection
* **Target Community:** Reddit’s r/movies (specifically comment sections within active threads).
* **Reasoning & Fit:** Film discourse is highly democratic, making it an excellent playground for text classification. A single thread discussing a blockbuster or awards season contender acts as a micro-ecosystem containing wildly varied text patterns. The community consists of amateur film scholars writing long-form breakdowns, casual viewers expressing immediate visceral feelings, and contrarians dropping provocative arguments to stir the pot. This high variance in structure, tone, and intent guarantees that our dataset will have clean stylistic boundaries to learn from, making it an ideal candidate for fine-tuning a text classifier.

---

## 2. Label Taxonomy
We define a three-tier taxonomy that evaluates the substantive nature of a comment rather than whether it is simply "good" or "bad."

* **reaction**  
  * *Definition:* An emotional, gut-level, or purely personal response to a movie without supporting structural arguments or filmmaking craft critique.
  * *Example 1:* "This movie absolutely destroyed me, I was sobbing in the theater for twenty minutes after the credits rolled."
  * *Example 2:* "An absolute masterpiece. 10/10. I’ve already bought tickets to see it again tomorrow!"
* **analysis**  
  * *Definition:* A structured, reasoned observation focusing on objective elements of filmmaking craft—such as direction, cinematography, screenplay, pacing, score, themes, or historical cinematic context.
  * *Example 1:* "Villeneuve’s use of low-frequency sound design creates an ambient, oppressive dread that makes the desert itself feel like a predatory character."
  * *Example 2:* "The non-linear editing structure works incredibly well because it directly mirrors the protagonist's fracturing memory and psychological unraveling."
* **hot_take**  
  * *Definition:* A bold, highly opinionated, or controversial claim stated with confidence but lacking verifiable evidence, detailed breakdown, or craft-based justification.
  * *Example 1:* "Christopher Nolan is a complete fraud who relies entirely on loud sound mixing to make his shallow movies seem profound."
  * *Example 2:* "I don't care what the critics say, this is easily the most overrated film of the entire decade."

---

## 3. Hard Edge Cases & Decision Rules
* **The Ambiguity:** The toughest boundary lies between a hot_take and an analysis when a user frames a personal gripe using pseudo-technical terms (e.g., "The pacing was awful," "The cinematography was bad"). 
* **The Decision Rule:** To be classified as analysis, the comment must answer **"how"** or **"why"** the technical element succeeded or failed. If a comment uses cinematic vocabulary strictly as decorative modifiers to amplify an opinion without providing a logical mechanism, it stays a hot_take (if aggressive/contrarian) or drops to a reaction (if purely expressing a personal vibe). 
  * *Example Edge Case:* "The pacing in Dune Part Two was atrocious; it felt like a 3-hour commercial." -> **Classified as hot_take**. While it mentions "pacing," it offers an exaggerated metaphor instead of a structured explanation of structural scene assembly or narrative bloat.

---

## 4. Data Collection Plan
* **Source Location:** Comments extracted from active r/movies threads, specifically: Post-Film Discussion Megathreads, "Unpopular Opinions" community posts, and Director Spotlight threads. 
* **Volume:** We will collect exactly 220 comments to maintain a 10% safety buffer over the required 200-post minimum.
* **Target Distribution:** We aim for an equal split of roughly 73 comments per class. No single label class will be allowed to exceed 50% of the total dataset.
* **Mitigation Strategy for Imbalance:** If a particular class (most likely analysis) falls below 20% of the dataset during collection, we will deliberately shift our scraping focus to deep-dive retrospective analysis threads (e.g., "Ten Years Later" threads) to boost representation.

---

## 5. Evaluation Metrics
* **Primary Metrics:** Overall Accuracy and Per-Class Macro F1-score.
* **Justification:** Overall Accuracy tells us how well the model performs globally across our entire test set. However, because our classes might still suffer minor distribution shifts, **Macro F1-score** is critical—it calculates the unweighted mean of our class F1-scores, treating all categories with equal importance. 
* **Granular Diagnostics:** We will also analyze the **Confusion Matrix** to look at directional misclassifications. Specifically, we need to track if the model routinely misclassifies a hot_take as an analysis. In a real-world community moderation tool, mistaking a toxic or inflammatory hot take for high-quality community analysis destroys user trust.

---

## 6. Definition of Success
* **Deployment Threshold:** To consider this fine-tuned model successful and viable for a production community plugin, it must achieve:
  1. An **Overall Accuracy >= 75%** on the locked test split.
  2. A **Macro F1-score >= 0.70**.
  3. A **minimum +5% performance lift** in Overall Accuracy compared to the zero-shot baseline model (Groq's llama-3.3-70b-versatile). If a costly, custom fine-tuned model cannot beat a general zero-shot prompt by at least 5%, the engineering overhead isn't justified.

---

## 7. AI Tool Plan
* **Label Stress-Testing:** We will prompt an LLM with our current taxonomy definitions and ask it to generate 5 complex borderline examples that purposefully sit on the knife-edge between analysis and hot_take to see if our Decision Rule holds up perfectly.
* **Annotation Assistance:** We will utilize our automated agent workflow (Sai) to pull 220 examples from r/movies and provide a suggested_label. We will explicitly keep track of this by storing Sai's suggestions and reasoning in our source data file, but **100% of the data points will be manually reviewed and corrected** by the repository owner to maintain absolute label integrity.
* **Failure Analysis:** Post-training, all misclassified text examples will be passed into an LLM to look for latent systematic errors. We will explicitly direct the AI to analyze whether text length, presence of explicit sarcasm, or heavy punctuation (e.g., exclamation points) are tricking the model's self-attention mechanism. We will verify its insights manually before finalizing the evaluation documentation.