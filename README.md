# KPMG AI Research Intelligence Agent (Team 1I)

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Jenna Hunte      | @jehunte      | Break Through Tech Coach                                                 |
| Kevin Koss       | @             | KPMG Challenge Advisor                                                   |
| Neha Ashwin      | @nehashwin    | Fellow                                                                   |
| Amina El Guenuni | @aminaelguenuni| Fellow                                                                  |
| Marvi Garg       | @marvigarg    | Fellow                                                                   |
| Jenvi Patel      | @jenvip       | Fellow                                                                   |
| Shakila Jafari   | @Shakila-Jafari| Fellow                                                                  |
| Dayanara Hernandez | @dh3174-jpg | Fellow |
| Linh Dang | @linhdangkhanh | Fellow |


---
## 🎯 **Project Highlights**

- Built a Retrieval-Augmented Generation (RAG) system that enables users to query a corpus of AI research papers using natural language and receive business-oriented insights with source citations.
- Developed an automated pipeline that collects new AI research papers from arXiv three times a week.
- Processed approximately 96 research papers into 3,600 searchable text chunks.
- Combined semantic and keyword-based search to find relevant papers and specific research passages.
- Developed a web application that presents executive insights, key takeaways, supporting research papers, and citations.

---

## 👩🏽‍💻 **Setup and Installation**

The project was developed collaboratively using GitHub. Access to the repository and application may depend on the permissions provided by the project maintainers.

### Clone the Repository

```bash
git clone https://github.com/Break-Through-Tech/KPMG-1I-ai-research-intelligence-agent-for-business-insight-translation.git
cd <repository-name>
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Mac/Linux**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Download and Prepare Data

The project uses publicly available AI research data sources, including arXiv papers and associated metadata such as titles, abstracts, authors, publication dates, and categories.

**Source:** [https://arxiv.org/list/cs.AI/recent](https://arxiv.org/list/cs.AI/recent) — arXiv Artificial Intelligence research papers

### Run the Application
The application uses a React frontend and a FastAPI backend. LangGraph coordinates the agent workflow, while Qdrant stores the searchable research collection.

```bash
python app.py
```

Or run the notebook:

```bash
jupyter notebook
```

---

## 🏗️ **Project Overview**

### Break Through Tech AI Program

This project was developed as part of the Break Through Tech AI Studio program in collaboration with KPMG. The project was designed to provide students with hands-on experience applying machine learning, generative AI, and retrieval systems to a real-world business challenge.

### Host Company and Business Objective

The project was sponsored by KPMG's Trusted AI Team. The objective was to create an AI-powered research intelligence agent capable of identifying, retrieving, and synthesizing relevant AI research findings into actionable business insights.

Today, AI researchers and business professionals often spend significant time manually searching for papers, reviewing abstracts, comparing findings, and summarizing information. This manual process limits the organization's ability to rapidly capitalize on emerging AI developments. The proposed solution augments this workflow by enabling faster discovery and interpretation of relevant research.

### Business Impact

By streamlining access to relevant AI research, this solution can:

- Reduce time spent monitoring AI developments.
- Improve organizational awareness of emerging AI opportunities and risks.
- Support client-facing conversations with evidence-backed insights.
- Accelerate internal knowledge sharing and thought leadership development.

---

## 📊 **Data Exploration**

The project leverages publicly available AI research datasets, primarily sourced from arXiv and related research repositories. Data includes:

- Research paper titles
- Abstracts
- Authors
- Publication dates
- Subject categories
- Associated metadata

### Data Preparation
To make the research searchable, we organize each paper into two levels:

1. Paper-level information

Each paper's title and abstract are stored as a high-level representation. This allows the agent to identify relevant papers based on their overall topic and meaning.

2. Text chunks

The full papers are divided into smaller chunks of approximately 500 tokens each. These chunks contain more specific information and findings from the papers. They allow the agent to retrieve relevant passages when answering a question.

We use the Nomic embedding model to convert text into numerical representations called embeddings. These are stored in Qdrant, our vector database.

### Data Organization

We use two separate Qdrant collections:

Paper-level collection (papers_high_level): Stores paper titles and abstracts to help identify relevant research.

Paper-chunk collection (paper_chunks): Stores smaller sections of full papers to help retrieve specific information.

This two-level structure allows the agent to first identify relevant papers and then locate the passages that can help answer a user's question.

Preprocessing activities may include:

- Metadata normalization
- Text cleaning
- Abstract parsing
- Document chunking for retrieval
- Embedding generation for semantic search

These preprocessing steps were intentionally lightweight to allow focus on retrieval quality and user experience rather than extensive ETL work.

### Exploratory Data Analysis (EDA)
The processed arXiv data can also be explored to understand the research available in the collection.

Potential analyses include:

- Distribution of papers by research category
- Publication trends over time
- Most-cited topics
- Emerging AI themes
- Author and institution frequency analysis

### Suggested Visualizations

- Topic distribution charts
- Publication trend line graphs
- Category heatmaps
- Semantic embedding visualizations
- Word clouds of research abstracts

---

## 🧠 **Model Development**

### Solution Architecture

The project centers on a Retrieval-Augmented Generation (RAG) architecture that:
Has two main stages.

1. Building the Research Knowledge Base
- Collect new AI research papers from arXiv three times a week.
- Extract paper information and full-text content.
- Store titles and abstracts as high-level paper representations.
- Divide full papers into smaller chunks of approximately 500 tokens.
- Generate embeddings using the Nomic embedding model.
- Store the information in separate Qdrant collections.

2. Answering User Questions
- A user submits a question through the React web application.
- The question goes through a validation step to check whether it is clear and relevant to the research library.
- The system searches Qdrant to retrieve relevant research passages using semantic and keyword-based search.
- The retrieved results are ranked, and the strongest evidence is selected.
- Qwen generates an answer based on the selected research.
- Citations are attached so users can trace the information back to its source papers.

FastAPI handles communication between the frontend and backend, while LangGraph coordinates the agent's workflow.

### Models and Technologies
arXiv: Provides free access to a large collection of academic research papers.

Nomic: Converts research text into embeddings so the system can find information based on meaning.

Qdrant: Provides a database for storing and searching research using semantic and keyword-based retrieval.

Qwen: Provides the language model used to generate answers. The team selected it because it is free, can run locally, and supports the project's goal of keeping research data on the local machine.

React and FastAPI: Provide the frontend and backend needed to make the agent accessible through a web application.

LangGraph: Helps coordinate the different steps involved in processing and answering a user's question.

### Retrieval and Answer Generation

The system uses two levels of information to retrieve relevant research:

- Paper titles and abstracts help identify papers that match the overall topic of a question.
- Smaller text chunks help locate specific passages and findings within those papers.

The retrieval process uses both semantic meaning and keyword matching. The results are ranked so that the most relevant passages can be selected and passed to the language model.

The language model then generates an answer using the retrieved research as evidence. Citations connect information in the answer to the supporting papers, allowing users to check the original sources.

### Evaluation Strategy
The agent is designed to provide answers that are relevant, understandable, and supported by research.

Important areas for evaluating the system include:

- Retrieval relevance
- Citation accuracy
- Answer quality
- Business usefulness

---

## 📈 **Results & Key Findings**

### Prototype Outcomes

The team developed a working AI Research Intelligence Agent that allows users to ask questions about AI research and receive business-oriented answers supported by source citations.

The current system can:

- Search approximately 96 processed research papers and 3,600 text chunks.
- Retrieve relevant research based on a user's question.
- Generate clear answers using information from retrieved papers.
- Provide citations that connect information in the response to its original research sources.
- Present an executive insight and key takeaways through a React web application.
- Display supporting research papers, ranked by relevance, along with the specific passages retrieved.
- Allow users to open original papers on arXiv, copy findings, and email structured summaries.

### Human-in-the-Loop Evaluation

To support responsible AI practices, all generated recommendations are reviewed by a human evaluator prior to use in decision-making, client communications, or thought leadership materials.

### Suggested Evaluation Metrics

- Precision@K & Recall@K
- **Q&A Accuracy:** how well did the solution answer questions? Typical RAG metrics (Context Relevance, Faithfulness, Answer Relevance)
- **Citation Accuracy:** how well did the solution cite proper sources?
- **Summarization Scoring/User Satisfaction Ratings:** how well did the solution summarize papers?
- **Qualitative Product Design/Human Relevance scoring:** how well was the UI/UX designed? How fast did it feel?

### Suggested Visualizations

- Retrieval performance charts
- Relevance scoring distributions
- Evaluation score dashboards
- Citation coverage analysis
- User feedback summary charts


---

## 🚀 **Next Steps**

### Current Limitations

- Reliance on publicly available research content.
- Limited availability of labeled ground-truth recommendation datasets.
- Human evaluation required for quality validation.
- Prototype scope limited to research retrieval and summarization.

### Future Enhancements

- Expand corpus coverage beyond arXiv.
- Incorporate enterprise knowledge repositories.
- Improve recommendation ranking quality.
- Add personalized research alerts.
- Develop richer evaluation benchmarks.
- Explore agent-driven multi-step retrieval workflows while maintaining human oversight.

---

## 📝 **License**

This project is licensed under an MIT License. *(confirm with coaches)*

---

## 📄 **References** (Optional but encouraged)

- arXiv Research Repository
- Azure OpenAI Documentation
- Retrieval-Augmented Generation (RAG) Research Literature
- Break Through Tech AI Studio Program Resources

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Special thanks to:

- Abhinav Raghunathan, KPMG AI + Data Labs, Technical Business Expert and lead Challenge Advisor, for project guidance, evaluation support, and domain expertise.
- AJ Jeter and the KPMG Trusted AI Team for sponsoring the project and providing business context.
- Break Through Tech AI Studio leadership, teaching assistants, and program staff for mentorship and technical support.
- All project stakeholders who contributed feedback throughout the project lifecycle.

This project demonstrates how GenAI and Retrieval-Augmented Generation can help organizations transform large volumes of research into actionable business intelligence while maintaining responsible AI governance practices.

