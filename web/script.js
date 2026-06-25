document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const navItems = document.querySelectorAll(".nav-item");
    const tabPanes = document.querySelectorAll(".tab-pane");
    const exampleButtonsContainer = document.getElementById("example-buttons");
    const abstractInput = document.getElementById("abstract-input");
    const clearBtn = document.getElementById("clear-btn");
    const classifyBtn = document.getElementById("classify-btn");
    
    const loadingOverlay = document.getElementById("loading-overlay");
    const resultsPlaceholder = document.getElementById("results-placeholder");
    const resultsDisplay = document.getElementById("results-display");
    
    const inferenceTimeEl = document.getElementById("inference-time");
    const cleanedWordsEl = document.getElementById("cleaned-words-count");
    const predictedChipsContainer = document.getElementById("predicted-chips");
    const metricsBarsContainer = document.getElementById("metrics-bars");
    const preprocessedTextEl = document.getElementById("preprocessed-text");
    
    // Image Modal Elements
    const modal = document.getElementById("image-modal");
    const modalImg = document.getElementById("modal-img");
    const modalCaption = document.getElementById("modal-caption");
    const modalClose = document.querySelector(".modal-close");
    const imageWrappers = document.querySelectorAll(".image-wrapper");

    // Map labels to class names for CSS styling
    function getLabelCode(label) {
        const l = label.toLowerCase();
        if (l.includes("vision") || l.includes("(cv)")) return "cv";
        if (l.includes("machine") || l.includes("(ml)")) return "ml";
        if (l.includes("natural") || l.includes("nlp")) return "nlp";
        if (l.includes("optimization") || l.includes("(opt)")) return "opt";
        if (l.includes("software") || l.includes("(se)")) return "se";
        return "default";
    }

    // 1. Tab Switching Logic
    navItems.forEach(item => {
        item.addEventListener("click", () => {
            const targetTab = item.getAttribute("data-tab");
            
            // Toggle active class on buttons
            navItems.forEach(btn => btn.classList.remove("active"));
            item.classList.add("active");
            
            // Toggle active class on panels
            tabPanes.forEach(pane => {
                if (pane.id === `tab-${targetTab}`) {
                    pane.classList.add("active");
                } else {
                    pane.classList.remove("active");
                }
            });
        });
    });

    // 2. Load API metadata (Examples, Labels, etc.)
    fetch("/api/info")
        .then(res => res.json())
        .then(data => {
            // Populate example buttons
            data.examples.forEach((example, idx) => {
                const btn = document.createElement("button");
                btn.className = "example-btn";
                btn.textContent = example.title;
                btn.addEventListener("click", () => {
                    abstractInput.value = example.text;
                    // Flash textarea outline to show it updated
                    abstractInput.style.borderColor = "var(--success)";
                    setTimeout(() => {
                        abstractInput.style.borderColor = "";
                    }, 500);
                });
                exampleButtonsContainer.appendChild(btn);
            });
        })
        .catch(err => {
            console.error("Failed to load metadata:", err);
            // Fallback hardcoded examples if API fails
            setupFallbackExamples();
        });

    function setupFallbackExamples() {
        const fallbacks = [
            {
                title: "Computer Vision",
                text: "Recent years have witnessed remarkable progress in Computer Vision. This paper proposes a data augmentation enhanced variational autoencoders for self-supervised learning. The key innovation is the proposed technique significantly reduces computational cost. local minimum optical flow We evaluate on COCO and pose estimation achieve comparable accuracy with 3x faster inference."
            },
            {
                title: "NLP & Soft. Eng.",
                text: "We introduce a new prompt engineering dictionary learning for Natural Language Processing that addresses convergence rate limitations. By combining curriculum learning with curriculum learning, our model adapts to new domains with static analysis. Experiments on Penn Treebank indicate our version control approach is both efficient and accurate."
            },
            {
                title: "Optimization & ML",
                text: "Machine Learning has seen significant progress with the advent of ensemble methods. However, coordinate descent scalability to large datasets remains a key regression challenge. We propose a skip connections based framework that adapts to new domains with global minimum minimal fine-tuning. Our method outperforms baselines by consistent Newton method improvements."
            }
        ];
        fallbacks.forEach(ex => {
            const btn = document.createElement("button");
            btn.className = "example-btn";
            btn.textContent = ex.title;
            btn.addEventListener("click", () => {
                abstractInput.value = ex.text;
            });
            exampleButtonsContainer.appendChild(btn);
        });
    }

    // 3. Clear Input
    clearBtn.addEventListener("click", () => {
        abstractInput.value = "";
        resultsPlaceholder.classList.remove("hidden");
        resultsDisplay.classList.add("hidden");
    });

    // 4. Classify Abstract Action
    classifyBtn.addEventListener("click", () => {
        const text = abstractInput.value.trim();
        if (!text) {
            alert("Please enter some text to classify.");
            return;
        }

        // Show loading state
        loadingOverlay.classList.remove("hidden");
        resultsPlaceholder.classList.add("hidden");
        resultsDisplay.classList.add("hidden");

        fetch("/api/classify", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ text: text })
        })
        .then(res => {
            if (!res.ok) {
                throw new Error("Server error occurred during classification.");
            }
            return res.json();
        })
        .then(data => {
            // Update metadata
            inferenceTimeEl.textContent = `${data.inference_time_ms.toFixed(2)} ms`;
            cleanedWordsEl.textContent = data.cleaned_words_count;
            preprocessedTextEl.textContent = data.cleaned_text || "(Empty after preprocessing)";

            // Update predicted labels chips
            predictedChipsContainer.innerHTML = "";
            if (data.predictions.length === 0) {
                const chip = document.createElement("span");
                chip.className = "pred-chip";
                chip.style.backgroundColor = "rgba(255, 255, 255, 0.05)";
                chip.style.border = "1px solid var(--border-color)";
                chip.style.color = "var(--text-secondary)";
                chip.textContent = "No Match / Below Threshold";
                predictedChipsContainer.appendChild(chip);
            } else {
                data.predictions.forEach(label => {
                    const chip = document.createElement("span");
                    const code = getLabelCode(label);
                    chip.className = `pred-chip ${code}`;
                    chip.textContent = label;
                    predictedChipsContainer.appendChild(chip);
                });
            }

            // Update probability progress bars
            metricsBarsContainer.innerHTML = "";
            data.all_probabilities.forEach(item => {
                const code = getLabelCode(item.label);
                const pct = (item.probability * 100).toFixed(1);
                
                const barItem = document.createElement("div");
                barItem.className = "metric-bar-item";
                
                barItem.innerHTML = `
                    <div class="metric-bar-label">
                        <span class="label-name">${item.label}</span>
                        <span class="label-val" style="color: var(--color-${code});">${pct}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill ${code}" style="width: 0%; color: var(--color-${code});"></div>
                    </div>
                `;
                metricsBarsContainer.appendChild(barItem);
                
                // Animate fill in next frame for visual smoothness
                requestAnimationFrame(() => {
                    const fill = barItem.querySelector(".bar-fill");
                    fill.style.width = `${pct}%`;
                });
            });

            // Transition from loading to showing result
            loadingOverlay.classList.add("hidden");
            resultsDisplay.classList.remove("hidden");
        })
        .catch(err => {
            loadingOverlay.classList.add("hidden");
            resultsPlaceholder.classList.remove("hidden");
            alert(err.message || "An error occurred.");
        });
    });

    // 5. Image Modal Viewer Zooming
    imageWrappers.forEach(wrapper => {
        wrapper.addEventListener("click", () => {
            const img = wrapper.querySelector("img");
            const title = wrapper.parentElement.querySelector("h3").textContent;
            const desc = wrapper.parentElement.querySelector(".card-desc").textContent;
            
            modal.classList.remove("hidden");
            modalImg.src = img.src;
            modalCaption.innerHTML = `<strong>${title}</strong> — ${desc}`;
        });
    });

    modalClose.addEventListener("click", closeModal);
    modal.addEventListener("click", (e) => {
        if (e.target === modal || e.target === modalClose) {
            closeModal();
        }
    });

    function closeModal() {
        modal.classList.add("hidden");
    }

    // Escape key closes modal
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !modal.classList.contains("hidden")) {
            closeModal();
        }
    });
});
