# Representative cited answers (QASPER dev, qwen3:8b)

Generated from `results/member3-qa-v1/qa-per-query.jsonl.gz` and the answer files; citations resolve to the listed chunks and source papers.

## Adaptive reranking recovers the answer RRF missed

**Question** (`qasper:e8a32460fba149003566969f92ab5dd94a8754a4`): What are the two neural embedding models?

**Reference answers:** Our first model is the Concept Raw Context model (CRC) which utilizes concept mentions in a large scale KB to jointly learn embeddings of both words and concepts. Our second model is the Concept-Concept Context model (3C) which learns the embeddings of concepts from their conceptual contexts (i.e., contexts containing surrounding concepts only) | Concept Raw Context model Concept-Concept Context model

**RRF** (F1 0.24, status `ok`): The two neural embedding models are the Show&Tell model and the LRCN1u model [C5].
  - [C5] `qasper:1912.08960:s8:p0:w180-o30:0-106` — Going Beneath the Surface: Evaluating Image Captioning for Grammaticality, Truthfulness and Diversity, section "Experimental Setup ::: Models": "We experiment with two image captioning models: the Show&Tell model BIBREF0 and the LRCN1u model BIBREF1. Both models follow the basic encoder-decoder architecture design that uses a CNN encoder to condense the visual in…"

**Adaptive** (F1 0.64, status `ok`): The two neural embedding models are the Concept Raw Context model (CRC) and the Concept-Concept Context model (3C) [C1].
  - [C1] `qasper:1702.03342:s0:p8:w180-o30:0-132` — Learning Concept Embeddings for Efficient Bag-of-Concepts Densification, section "Introduction" (gold evidence paragraph): "In this paper we propose two neural embedding models in order to learn continuous concept vectors based on the skip-gram model BIBREF11 . Our first model is the Concept Raw Context model (CRC) which utilizes concept ment…"

## Correct, cited answer

**Question** (`qasper:899ed05c460bf2aa0aa65101cad1986d4f622652`): How big is dataset of car-speak language?

**Reference answers:** $3,209$ reviews  | $3,209$ reviews about 553 different cars from 49 different car manufacturers

**Adaptive** (F1 0.81, status `ok`): The dataset of car-speak language contains $3,209$ reviews about 553 different cars from 49 different car manufacturers [C2].
  - [C2] `qasper:2002.02070:s4:p0:w180-o30:0-83` — Understanding Car-Speak: Replacing Humans in Dealerships, section "Translating Car-Speak" (gold evidence paragraph): "Our data set contains $3,209$ reviews about 553 different cars from 49 different car manufacturers. In order to accomplish our goal of translating and classifying car-speak we need to filter our data set so that we only …"

## Incorrect answer despite citations

**Question** (`qasper:03ebb29c08375afc42a957c7b2dc1a42bed7b713`): How is the effectiveness of this pipeline approach evaluated?

**Reference answers:** proposed ontology, which, in our evaluation procedure, was populated with 3121 events entries from 51 documents.

**Adaptive** (F1 0.10, status `ok`): The effectiveness of the pipeline approach is evaluated by comparing the Lead-3 baseline with the Lead-3-AMR baseline, where errors introduced by the AMR parser and generator are nullified by introducing similar errors in the leading three sentences of each document. This allows for a fair evaluation of step-2's effectiveness against the Lead-3 baseline [C1].
  - [C1] `qasper:1706.01678:s7:p3:w180-o30:0-128` — Text Summarization using Abstract Meaning Representation, section "Baselines": "Directly comparing the Lead-3 baseline, with AMR based pipeline to evaluate the effectiveness of step-2 is an unfair comparison because of the errors introduced by imperfect parser and generator in the AMR pipeline. Thus…"

