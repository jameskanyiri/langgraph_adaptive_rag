# 🤖 LangGraph Adaptive RAG

An intelligent question-answering system built with LangGraph that implements Adaptive RAG (Retrieval Augmented Generation) patterns. This system implements a sophisticated approach to RAG that combines query analysis with active, self-corrective retrieval strategies.

## 📖 What is Adaptive RAG?

Adaptive RAG is an advanced implementation that intelligently routes queries through different processing paths based on query analysis. Our system specifically routes between:

- **Web Search Path**: For questions about recent events or real-time information
- **Self-corrective RAG Path**: For questions related to our knowledge index

This approach ensures optimal information retrieval by:

1. Analyzing the query type and intent
2. Selecting the most appropriate retrieval strategy
3. Implementing self-correction mechanisms for improved accuracy
4. Maintaining conversation memory through intelligent note-taking

A key advantage of this system is its built-in note-taking capability, which:

- Captures and retains important information from previous interactions
- Reduces unnecessary web searches and knowledge base retrievals
- Provides context-aware responses by leveraging historical conversation notes
- Improves response efficiency and reduces computational overhead

## 🌟 Key Features

- **Adaptive Query Processing**: Transforms and routes queries intelligently based on context
- **Multi-Source Knowledge Retrieval**: Combines document store and web search capabilities
- **Dynamic Response Generation**: Adapts response strategies based on query type and available information
- **Automated Note Taking**: Captures and maintains context from conversations
- **Quality Assessment**: Grades retrieval results to ensure high-quality responses
- **Vector Store Integration**: Uses Qdrant for efficient document storage and retrieval
- **PDF Document Ingestion**: Support for processing and indexing PDF documents

## 🛠️ Tech Stack

- **Framework**: LangGraph + FastAPI
- **Language Models**: OpenAI GPT models via LangChain
- **Vector Store**: Qdrant
- **Document Processing**: PyPDF, LangChain Document Loaders
- **Caching**: Redis
- **Database**: PostgreSQL
- **Containerization**: Docker + Docker Compose

## 📋 Prerequisites

- [Docker](https://docs.docker.com/get-docker/)
- [Docker Compose](https://docs.docker.com/compose/install/)
- Python 3.13+
- OpenAI API Key
- (Optional) LangSmith API Key for tracing

## ⚙️ Environment Configuration

Create a `.env` file in the project root:

```dotenv
# Required APIs
OPENAI_API_KEY=your_openai_api_key
LANGSMITH_API_KEY=your_langsmith_key

# LangChain Configuration
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=langgraph_adaptive_rag

# Qdrant Configuration
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION_NAME=your_collection_name
```

## 🚀 Getting Started

1. **Build the Docker Image**:

   ```bash
   docker build -t langgraph_adaptive_rag .
   ```

2. **Start the Services**:

   ```bash
   docker-compose up --build
   ```

3. **Access the Application**:
   - API Endpoint: http://localhost:8123
   - Swagger Documentation: http://localhost:8123/docs
   - LangGraph Studio: https://smith.langchain.com/studio/?baseUrl=http://localhost:8123

## 📚 API Endpoints

### Document Ingestion

```http
POST /ingest
Content-Type: application/json

{
    "document_url": ["https://path.to/your/document.pdf"]
}
```

## 🔌 Services & Ports

| Service     | Host Port | Container Port | Description              |
| ----------- | --------- | -------------- | ------------------------ |
| API Service | 8123      | 8000           | Main application API     |
| PostgreSQL  | 5433      | 5432           | Persistent storage       |
| Redis       | 6379      | 6379           | Cache & state management |

## 💾 Data Persistence

Docker volumes are configured for persistent data storage:

```yaml
volumes:
  langgraph-data:
    driver: local
```

## 🔍 Architecture Overview

The system implements a graph-based workflow using LangGraph with the following key components:

### Query Processing Pipeline

1. **Query Transformation**: Analyzes and enhances user queries for optimal processing
2. **Query Analysis & Routing**: Determines whether to use web search or knowledge base retrieval
3. **Search Query Generation**: Creates optimized search queries based on the routing decision

### Retrieval Paths

1. **Web Search Path**:

   - Handles queries about recent events or real-time information
   - Uses web search APIs to fetch current information
   - Processes and validates web search results

2. **Self-corrective RAG Path**:
   - Retrieves information from the indexed knowledge base
   - Implements retrieval grading for quality assessment
   - Performs iterative self-correction when needed

### Intelligent Memory Management

1. **Note Taking**:
   - Automatically captures key information from conversations
   - Maintains a structured memory of previous interactions
   - Reduces redundant retrievals and searches
   - Enables context-aware responses

### Response Generation

1. **Context Integration**: Combines retrieved information with conversation notes
2. **Draft Response**: Creates initial response using all available context
3. **Quality Assessment**: Evaluates response quality and relevance
4. **Final Response**: Generates the final, refined response

The system uses a flexible graph structure that allows for:

- Dynamic path selection based on query type
- Iterative improvement of responses
- Quality control at multiple stages
- Context preservation across interactions

## 🛟 Troubleshooting

- **API Connection Issues**: Verify all required environment variables are set
- **Document Processing Errors**: Ensure PDF documents are accessible and properly formatted
- **Vector Store Connectivity**: Check Qdrant connection settings and API key
- **Port Conflicts**: Adjust port mappings in docker-compose.yml if needed

## 🔒 Security Notes

- Store API keys securely in environment variables
- Use appropriate access controls for the Qdrant instance
- Follow security best practices for production deployments

## 📝 Development

The project uses modern Python tooling:

- FastAPI for API development
- LangGraph for workflow orchestration
- LangChain for LLM integration
- Pydantic for data validation

## 🗺️ Development Roadmap

### Planned Improvements

#### Context Engineering

- [ ] Implement hierarchical context management
- [ ] Add context compression techniques
- [ ] Develop better context relevancy scoring
- [ ] Implement context window optimization
- [ ] Add support for long-term memory storage

#### Vectorless RAG Implementation

- [ ] Integrate keyword-based retrieval
- [ ] Implement BM25 scoring
- [ ] Add hybrid retrieval (vector + vectorless)
- [ ] Develop fallback retrieval mechanisms
- [ ] Add retrieval method performance tracking

#### General Enhancements

- [ ] Improve response quality assessment
- [ ] Add more sophisticated query routing logic
- [ ] Implement A/B testing for retrieval methods
- [ ] Add support for streaming responses
- [ ] Enhance error handling and recovery

We welcome contributions in any of these areas! See our contribution guidelines for more details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
