"""
generate_samples.py
-------------------
Generates synthetic .txt sample documents for benchmarking.
Each document is a realistic-length text (~500–1500 words) covering topics
relevant to HPC, distributed systems, and AI — so keyword extraction
produces meaningful output.
"""

import random
import string
from pathlib import Path

TOPICS = [
    ("distributed_systems", """
Distributed systems are collections of independent computers that appear to users as a single coherent system.
The fundamental challenge in distributed computing is achieving consistency, availability, and partition tolerance —
known as the CAP theorem, which states that no distributed system can simultaneously guarantee all three properties.
Consensus algorithms such as Raft and Paxos allow distributed nodes to agree on a shared state even in the
presence of failures. Raft achieves this through leader election, log replication, and commitment rules that
ensure strong consistency across the cluster. In contrast, eventual consistency models like those used in
Amazon's Dynamo database prioritise availability and partition tolerance over strict consistency, making them
suitable for large-scale distributed storage where latency matters more than immediate consistency. Fault
tolerance is achieved through replication, where data is stored on multiple nodes so that the failure of
any single node does not result in data loss. Load balancing algorithms distribute incoming requests across
available servers to prevent hotspots and ensure optimal resource utilisation. The design of distributed
systems requires careful consideration of network latency, bandwidth constraints, and the possibility of
Byzantine failures where nodes may behave arbitrarily or maliciously.
"""),

    ("parallel_computing", """
Parallel computing exploits multiple processing units to solve computational problems faster than serial execution.
The theoretical speedup achievable through parallelisation is described by Amdahl's Law, which states that the
maximum improvement is limited by the sequential fraction of the program. In practice, modern high-performance
computing systems use a combination of shared-memory parallelism through OpenMP directives and distributed-memory
parallelism through the Message Passing Interface. OpenMP enables parallelisation of loops and sections of code
across multiple cores within a single node, using threads that share a common memory space. MPI enables
communication between separate processes running on different nodes in a cluster, using point-to-point and
collective communication operations. Modern supercomputers such as those in the TOP500 list achieve performance
in the exaflop range by combining thousands of nodes, each with multiple processors and accelerators. GPU
acceleration has become increasingly important in scientific computing, with CUDA and OpenCL providing
programming interfaces for massively parallel computations on thousands of GPU cores. Performance engineering
involves profiling code to identify bottlenecks, then applying optimisations such as vectorisation, cache
blocking, and communication overlap to maximise throughput on target architectures.
"""),

    ("machine_learning_hpc", """
Training large machine learning models requires significant computational resources, and scaling to very large
datasets necessitates distributed training across multiple nodes. Data parallelism distributes batches of
training data across worker nodes, each computing gradients independently, which are then aggregated through
all-reduce operations. Model parallelism distributes different layers of a neural network across devices when
the model is too large to fit in the memory of a single accelerator. Frameworks such as PyTorch Distributed
and TensorFlow's MirroredStrategy implement these techniques with efficient communication backends including
NCCL for GPU-to-GPU communication. The challenge of synchronous distributed training is the overhead of
gradient communication, which can become a bottleneck when the ratio of communication to computation is high.
Asynchronous training methods such as Hogwild allow workers to update shared parameters without synchronisation,
improving throughput at the cost of some convergence stability. Inference at scale presents different challenges:
serving millions of requests per second requires batching, caching, and efficient model quantisation to reduce
latency while maintaining accuracy. Retrieval-augmented generation systems must balance the latency of vector
database lookups with the computational cost of language model inference.
"""),

    ("high_performance_storage", """
High-performance storage systems are critical infrastructure for scientific computing and large-scale data
analytics. Parallel file systems such as Lustre and GPFS are designed to provide high aggregate bandwidth
by striping data across many storage devices simultaneously. The performance of I/O-intensive applications
depends heavily on access patterns: sequential reads and writes can saturate available bandwidth, while
random access patterns suffer from high latency due to seek times and metadata operations. Object storage
systems such as Amazon S3 and Ceph trade POSIX compliance for horizontal scalability, making them suitable
for storing large numbers of small objects in cloud environments. Data compression and deduplication reduce
storage requirements and can improve effective bandwidth by reducing the amount of data transferred. Tiered
storage architectures place frequently accessed data on fast NVMe SSDs, less frequent data on HDDs, and
archival data on tape or cold object storage, optimising cost and performance across the storage hierarchy.
Checkpointing in long-running simulations requires writing large amounts of data quickly to persistent storage
to enable recovery from failures without losing excessive computation time.
"""),

    ("quantum_computing", """
Quantum computing exploits quantum mechanical phenomena such as superposition and entanglement to perform
certain computations exponentially faster than classical computers. A quantum bit, or qubit, can exist in a
superposition of zero and one simultaneously, enabling quantum algorithms to explore many solution paths in
parallel. Shor's algorithm demonstrates the potential of quantum computing for factoring large integers in
polynomial time, which would have profound implications for public-key cryptography. Grover's algorithm
provides a quadratic speedup for unstructured search problems. The primary challenge facing quantum computing
today is quantum decoherence, where interactions with the environment cause qubits to lose their quantum
properties. Quantum error correction codes such as the surface code can protect quantum information by
encoding logical qubits across many physical qubits, but require significant overhead in qubit count.
Variational quantum eigensolvers and the quantum approximate optimisation algorithm represent near-term
approaches that can run on noisy intermediate-scale quantum devices without full error correction. Hybrid
classical-quantum algorithms combine quantum subroutines with classical optimisation loops to achieve
practical advantages on current hardware.
"""),

    ("network_protocols", """
Network communication protocols form the foundation of distributed computing, determining how data is
transmitted, routed, and reliably delivered across interconnected systems. The Transmission Control Protocol
provides reliable, ordered delivery of data streams over IP networks through sequence numbers, acknowledgements,
and retransmission of lost packets. For latency-sensitive applications such as high-frequency trading and
real-time gaming, the User Datagram Protocol is preferred because it eliminates the overhead of connection
establishment and acknowledgement, accepting some packet loss in exchange for lower latency. Remote Direct
Memory Access technology allows network adapters to directly transfer data between the memory of remote
nodes without involving the CPU, dramatically reducing latency and CPU overhead in high-performance computing
environments. InfiniBand interconnects are widely used in supercomputers because they provide very high
bandwidth and very low latency compared to conventional Ethernet. The RDMA over Converged Ethernet standard
brings RDMA capabilities to standard Ethernet hardware, making these performance benefits accessible in
data centre environments. Congestion control algorithms must balance throughput and fairness when many flows
compete for shared network resources.
"""),

    ("big_data_analytics", """
Big data analytics involves processing and analysing datasets that are too large to fit in the memory of a
single machine, requiring distributed processing frameworks that can scale horizontally across clusters.
Apache Hadoop introduced the MapReduce programming model for processing large datasets by breaking computation
into map and reduce phases that can be parallelised across many nodes. Apache Spark improved upon MapReduce
by keeping intermediate results in memory rather than writing them to disk, achieving significant speedups
for iterative algorithms such as machine learning model training. The Spark DataFrame API provides a
high-level abstraction for structured data processing, enabling query optimisation through the Catalyst
engine. Stream processing frameworks such as Apache Kafka and Apache Flink enable real-time processing of
continuous data streams with low latency and exactly-once semantics. The lambda architecture combines batch
processing for historical data with stream processing for real-time data, providing both accuracy and
low latency. Column-oriented storage formats such as Parquet and ORC improve query performance by enabling
predicate pushdown and efficient compression of columnar data. Data partitioning strategies determine how
data is distributed across nodes, affecting both storage efficiency and query performance.
"""),

    ("computer_architecture", """
Modern computer architectures are designed to maximise throughput and energy efficiency for a diverse range
of workloads. The memory hierarchy places small, fast cache memories close to the processor to hide the
latency of accessing main memory, with multiple levels of cache providing a trade-off between size and speed.
Cache coherence protocols such as MESI ensure that multiple processor cores accessing shared data see a
consistent view, even when that data is cached in different cores' local caches. Non-uniform memory access
architectures place memory banks close to specific processor cores, reducing latency for local accesses while
requiring careful data placement to avoid performance degradation from remote accesses. Simultaneous
multithreading allows a single processor core to execute instructions from multiple threads simultaneously
by sharing execution units, improving throughput when individual threads cannot fully utilise the available
functional units. Vector processing units enable single-instruction multiple-data operations that apply the
same operation to multiple data elements simultaneously, providing significant speedup for data-parallel
workloads such as image processing and scientific simulations. The memory bandwidth of a processor limits
the rate at which data can be supplied to the execution units, making bandwidth-bound algorithms a critical
performance concern in high-performance computing.
"""),
]


def _generate_doc(topic_name: str, content: str, extra_sentences: int = 0) -> str:
    """Build a realistic document with title, abstract, and body."""
    title = topic_name.replace("_", " ").title()
    abstract = content.strip().split(".")[0] + "."

    extra = ""
    if extra_sentences > 0:
        filler_words = [
            "performance", "scalability", "algorithm", "parallel", "distributed",
            "system", "computing", "data", "network", "memory", "processor",
            "efficient", "robust", "reliable", "optimise", "throughput", "latency",
        ]
        sentences = []
        for _ in range(extra_sentences):
            n = random.randint(8, 20)
            sentence = " ".join(random.choices(filler_words, k=n)).capitalize() + "."
            sentences.append(sentence)
        extra = " ".join(sentences)

    return f"{title}\n\nAbstract: {abstract}\n\n{content.strip()}\n\n{extra}\n"


def generate_samples(output_dir: str, n: int = 20) -> list[str]:
    """
    Generate n sample .txt documents in output_dir.
    Documents cycle through TOPICS with slight variation in length.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    generated = []

    for i in range(n):
        topic_name, content = TOPICS[i % len(TOPICS)]
        extra = random.randint(0, 10)
        text = _generate_doc(topic_name, content, extra_sentences=extra)
        filename = f"{output_dir}/doc_{i:03d}_{topic_name}.txt"
        Path(filename).write_text(text, encoding="utf-8")
        generated.append(filename)

    print(f"[generate_samples] Created {len(generated)} documents in '{output_dir}'")
    return generated


if __name__ == "__main__":
    generate_samples("data/samples", n=30)
