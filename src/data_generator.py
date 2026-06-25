import csv
import random
from src.utils import get_data_raw_path, ensure_dir, DATA_RAW

random.seed(42)

LABELS = ["Machine Learning (ML)", "Computer Vision (CV)",
          "Natural Language Processing (NLP)", "Optimization (OPT)",
          "Software Engineering (SE)"]

ML_WORDS = ["neural network", "deep learning", "supervised", "unsupervised",
            "classification", "regression", "training", "inference",
            "gradient descent", "backpropagation", "overfitting", "underfitting",
            "cross-validation", "hyperparameter", "ensemble", "random forest",
            "support vector machine", "kernel", "feature extraction", "dimensionality reduction",
            "transfer learning", "semi-supervised", "active learning", "reinforcement learning",
            "batch normalization", "dropout", "activation function", "loss function"]

CV_WORDS = ["image", "object detection", "segmentation", "convolutional",
            "feature map", "edge detection", "optical flow", "image classification",
            "semantic segmentation", "instance segmentation", "generative adversarial",
            "autoencoder", "visual question answering", "pose estimation", "tracking",
            "image registration", "super-resolution", "image captioning",
            "spatial transformer", "deformable convolution", "attention mechanism"]

NLP_WORDS = ["text", "token", "embedding", "transformer", "attention",
             "sequence", "language model", "sentiment", "named entity recognition",
             "part-of-speech", "dependency parsing", "neural machine translation",
             "text summarization", "question answering", "word embedding",
             "recurrent neural network", "long short-term memory", "gated recurrent unit",
             "self-attention", "large language model", "pretrained", "fine-tuning",
             "prompt engineering", "chain-of-thought", "semantic parsing"]

OPT_WORDS = ["convex optimization", "gradient", "stochastic gradient descent",
             "Newton method", "quasi-Newton", "BFGS", "Adam optimizer",
             "learning rate scheduling", "constraint optimization", "linear programming",
             "quadratic programming", "dual decomposition", "proximal gradient",
             "subgradient method", "coordinate descent", "evolutionary algorithm",
             "particle swarm", "simulated annealing", "genetic algorithm",
             "objective function", "convergence rate", "global minimum", "local minimum"]

SE_WORDS = ["software", "testing", "debugging", "refactoring", "version control",
            "continuous integration", "deployment", "microservice", "architecture",
            "code review", "test-driven development", "agile", "scrum",
            "requirements engineering", "design pattern", "code smell",
            "software maintenance", "program analysis", "static analysis",
            "dynamic analysis", "fuzzing", "symbolic execution", "regression testing"]

TOPIC_KEYWORDS = {
    "Machine Learning (ML)": ML_WORDS,
    "Computer Vision (CV)": CV_WORDS,
    "Natural Language Processing (NLP)": NLP_WORDS,
    "Optimization (OPT)": OPT_WORDS,
    "Software Engineering (SE)": SE_WORDS
}

TEMPLATES = [
    "This paper presents a novel approach to {topic_a} by leveraging {method}. "
    "Our proposed framework achieves state-of-the-art results on {dataset}. "
    "We demonstrate that {finding}. The experimental evaluation shows {result}.",

    "We introduce a new {method} for {topic_a} that addresses the limitations of existing approaches. "
    "By combining {technique1} with {technique2}, our model is able to {capability}. "
    "Experiments on {dataset} indicate {finding}.",

    "In this work, we explore the application of {method} to {topic_a}. "
    "Our approach builds upon recent advances in {topic_b} and extends them to {task}. "
    "The proposed system achieves {result} on standard benchmarks. {finding}.",

    "{topic_a} has seen significant progress with the advent of {method}. "
    "However, {challenge} remains a key challenge. "
    "We propose a {technique1} based framework that {capability}. "
    "Our method outperforms baselines by {result}.",

    "We study the problem of {topic_a} in the context of {topic_b}. "
    "A {method} based solution is presented which utilizes {technique1} "
    "and {technique2} to achieve {capability}. "
    "Comprehensive experiments on {dataset} demonstrate {finding}.",

    "Recent years have witnessed remarkable progress in {topic_a}. "
    "This paper proposes a {technique1} enhanced {method} for {task}. "
    "The key innovation is {finding}. "
    "We evaluate on {dataset} and achieve {result}.",

    "This work addresses {challenge} in {topic_a} using {method}. "
    "Our framework integrates {technique1} with {technique2} "
    "to enable {capability}. Extensive experiments show {finding}. "
    "Code and data are available publicly.",

    "We present a comprehensive study of {method} for {topic_a} and {topic_b}. "
    "Through systematic analysis, we identify {finding}. "
    "The proposed modifications lead to {result} on {dataset}. "
    "Our work provides insights into {task}."
]

DATASETS = [
    "ImageNet", "COCO", "CIFAR-10", "CIFAR-100", "MNIST",
    "SQuAD", "GLUE", "SuperGLUE", "WikiText-103", "Penn Treebank",
    "20 Newsgroups", "Reuters-21578", "Amazon Reviews",
    "PubMed", "ArXiv Abstracts", "Google Books Ngrams",
    "Cityscapes", "KITTI", "ADE20K", "Pascal VOC"
]

TASKS = [
    "multi-label classification", "sequence labeling", "representation learning",
    "few-shot learning", "zero-shot learning", "domain adaptation",
    "multi-task learning", "continual learning", "meta-learning",
    "self-supervised learning", "contrastive learning", "data augmentation"
]

FINDINGS = [
    "our method generalizes well to unseen domains",
    "the proposed technique significantly reduces computational cost",
    "our model achieves better representation quality",
    "the attention mechanism captures long-range dependencies effectively",
    "our approach is both efficient and accurate",
    "the method shows remarkable robustness to noise",
    "our framework can be extended to various downstream tasks",
    "extensive ablations validate each design choice",
    "our model learns interpretable features",
    "the proposed loss function leads to better convergence"
]

CHALLENGES = [
    "scalability to large datasets", "handling class imbalance",
    "model interpretability", "computational efficiency",
    "generalization to out-of-distribution samples",
    "data scarcity and annotation cost", "domain shift",
    "catastrophic forgetting", "bias and fairness",
    "adversarial robustness"
]

METHODS = [
    "deep neural networks", "transformer architectures", "graph neural networks",
    "convolutional neural networks", "recurrent neural networks",
    "attention-based models", "diffusion models", "variational autoencoders",
    "generative adversarial networks", "reinforcement learning",
    "Bayesian inference", "ensemble methods", "decision trees",
    "gradient boosting", "sparse coding", "dictionary learning"
]

TECHNIQUES = [
    "data augmentation", "knowledge distillation", "model pruning",
    "quantization", "contrastive learning", "curriculum learning",
    "hard negative mining", "label smoothing", "mixup",
    "dropout", "batch normalization", "layer normalization",
    "residual connections", "skip connections", "attention pooling"
]


def pick_labels():
    num_labels = random.choices([1, 2, 3], weights=[30, 50, 20])[0]
    return sorted(random.sample(LABELS, k=num_labels))


def generate_abstract(assigned_labels):
    if len(assigned_labels) == 1:
        topic_a = assigned_labels[0]
        topic_b = random.choice([l for l in LABELS if l != topic_a])
    elif len(assigned_labels) == 2:
        topic_a, topic_b = assigned_labels[0], assigned_labels[1]
    else:
        topic_a, topic_b = assigned_labels[0], assigned_labels[1]

    method = random.choice(METHODS)
    dataset = random.choice(DATASETS)
    task = random.choice(TASKS)
    finding = random.choice(FINDINGS)
    challenge = random.choice(CHALLENGES)
    technique1 = random.choice(TECHNIQUES)
    technique2 = random.choice(TECHNIQUES)

    template = random.choice(TEMPLATES)

    result = random.choice([
        "a 5-15% improvement over baselines",
        "competitive performance with significantly fewer parameters",
        "new state-of-the-art results",
        "comparable accuracy with 3x faster inference",
        "consistent improvements across all metrics",
        "superior performance in low-resource settings"
    ])

    capability = random.choice([
        "effectively capture complex patterns in the data",
        "handle long-range dependencies in sequences",
        "learn robust representations invariant to nuisances",
        "scale to millions of examples efficiently",
        "adapt to new domains with minimal fine-tuning",
        "produce high-quality outputs with fewer artifacts",
        "generalize across diverse input distributions"
    ])

    abstract = template.format(
        topic_a=topic_a.split(" (")[0],
        topic_b=topic_b.split(" (")[0],
        method=method,
        dataset=dataset,
        task=task,
        finding=finding,
        challenge=challenge,
        technique1=technique1,
        technique2=technique2,
        capability=capability,
        result=result
    )

    for label in assigned_labels:
        extra = random.sample(TOPIC_KEYWORDS[label], k=random.randint(1, 3))
        for kw in extra:
            insert_pos = random.randint(0, len(abstract.split()) - 1)
            words = abstract.split()
            words.insert(insert_pos, kw)
            abstract = " ".join(words)

    return abstract


def generate_dataset(num_samples=1000):
    ensure_dir(DATA_RAW)
    filepath = get_data_raw_path()
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "abstract", "labels"])
        for i in range(1, num_samples + 1):
            labels = pick_labels()
            abstract = generate_abstract(labels)
            writer.writerow([i, abstract, ";".join(labels)])
    print(f"Dataset generated: {filepath} ({num_samples} samples)")
    return filepath


if __name__ == "__main__":
    generate_dataset()
