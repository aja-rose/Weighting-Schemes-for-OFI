# Guidelines for the Final Project Presentation and Written Report

**MATH 285J -- Spring 2026: Agentic AI for Autonomous Research in Quantitative Finance**

Mihai Cucuringu
June 9, 2026

Please find below some guidelines regarding both the final project presentation and the final written report. The presentation could be viewed as a **mid-project research seminar** and as a **skeleton of the final paper**, rather than as a fully completed project, though some of you may have a more complete version in place by now. You will still have approximately 10 days after the presentation to continue developing the project if you wish, run additional experiments, improve the methodology, and refine the final write-up.

## 1. Overleaf Repository and Submission Logistics

1. If you have not already done so, please send me an email clarifying the name of your Overleaf repository (which should contain at this stage, at the very least, the proposal tex). When you submitted the final project, if it is not immediately obvious from the repository structure, please indicate the name of the main LaTeX file corresponding to your final project submission. It is always helpful to have the primary file named `main.tex`.

2. Please rename your Overleaf repository so that it includes "285J\_2026" as well as the names of all group members, either last names or first and last names. Adding a few descriptive keywords related to the project topic is also encouraged.

3. If you currently maintain a separate Overleaf repository containing the original project proposal, please consider consolidating everything into a single repository. Having one central repository makes it easier for me to follow the evolution of the project and provide feedback.

## 2. Possible Extended Submission

If you would like to further discuss your project and potentially explore submitting it, or an extended version of it, to a venue such as the ICAIF conference, the Quantitative Finance journal, a workshop related to agentic AI in finance, or another suitable conference or journal, please let me know. This is entirely optional, but I would be happy to meet sometime during the coming weeks, either online or in person, to discuss this.

For example, the ICAIF deadline is August 2, which may be a realistic target for some projects if the results are promising and there is interest in continuing the work beyond the course.

## 3. Presentation as a Skeleton of the Final Report

The goal of the presentation is not necessarily to showcase a fully completed project (especially since the Claude credits have only been sorted out relatively recently, and some of you had a late start on the project). Instead, think of it as a research update that should clearly communicate:

- what problem you are studying;
- what data you are using;
- what methodology you have developed or implemented;
- what results you have obtained so far;
- where agentic AI tools were used along the way;
- what remains to be completed before the final written submission.

In other words, the presentation should be a structured preview of the final project report. Some sections may be preliminary, but the overall narrative should already be clear.

## 4. Structure of the Presentation and Written Report

Your project presentation and final report should contain the following components.

### 4.1 Motivation and Research Question

- What problem are you trying to solve?
- Why is it important?
- What is the main hypothesis, contribution, or research question?
- How does your project differ from existing work?

### 4.2 Related Literature

- Briefly discuss the most relevant papers.
- Explain how your project relates to existing work.
- Clearly identify the gap your project is trying to address.
- Make sure the bibliography is sufficiently developed. A paper of this length would typically cite at least 20--25 references.

### 4.3 Data

- Data source(s).
- Sample period.
- Number of observations, assets, events, trades, or limit order book messages, as applicable.
- Key variables and features.
- Data cleaning and preprocessing steps.
- Any important limitations of the data.

### 4.4 Methodology

- Description of the proposed framework.
- Models and algorithms used.
- Feature engineering.
- Training, validation, and testing procedure.
- Evaluation metrics.
- Baselines used for comparison.
- Any hyperparameters or implementation choices that are important for reproducibility.

### 4.5 Agentic AI Workflow

Please explicitly discuss where agentic tools were used throughout the project. Examples include:

- literature review;
- idea generation and hypothesis development;
- coding assistance;
- debugging;
- data acquisition and processing;
- experiment design;
- visualization;
- interpretation of results;
- report writing.

It is equally useful to discuss where these tools worked well, where they failed, and where substantial human intervention was required. In particular, include some reflection on the following question:

> *What would have been impossible, or substantially slower, without the use of agentic AI tools?*

### 4.6 Results

- Main empirical findings.
- Comparison with benchmarks and simple baselines.
- Statistical and/or economic significance.
- Tables and figures summarizing the main results.
- Negative results, if they are informative.

### 4.7 Robustness Checks and Ablations

If applicable, include robustness checks and ablation studies, such as:

- sensitivity to hyperparameters;
- alternative model specifications;
- different sample periods;
- different assets or markets;
- alternative forecasting horizons;
- component-removal studies;
- comparisons against simpler versions of your own method.

### 4.8 Limitations and Future Work

- Current limitations of the project.
- Open issues.
- Missing experiments.
- Data limitations.
- What remains to be completed before the final submission.
- Possible extensions beyond the course.
- What you would pursue with a larger compute or credit budget (e.g., experiments deferred due to cost or API limits).

## 5. Use Previous ICAIF Papers as Structural Examples

I have previously shared/mentioned a number of ICAIF papers. Please have a look at their overall structure and aim to emulate the style and organization where appropriate.

In particular, pay attention to:

- how the abstract is structured;
- how the introduction motivates the problem;
- how the contribution is stated clearly;
- how the related literature is integrated into the narrative;
- how the data and methodology sections are organized;
- how empirical results are presented;
- how figures and tables are captioned;
- how robustness checks and limitations are discussed.

The goal is not to copy any specific paper, but to use these examples as templates for how to present a quantitative finance research project in a professional research-paper format.

## 6. General Writing and Presentation Guidelines

1. If applicable, consider giving your method or algorithm a meaningful and memorable acronym. A good acronym can make the work easier to refer to and more memorable to readers.

2. Keep the abstract self-contained. It should briefly and clearly state the problem, method, key results, and contribution.

3. Check carefully for typos throughout the paper. Avoid informal language and use a precise, technical writing style appropriate for a scientific audience.

4. Make sure there is enough literature cited throughout the paper, especially in the introduction and related work sections.

5. In figures, the font size of axis labels, legends, and tick labels should be readable and roughly comparable to the main text size.

6. Every figure should have a sufficiently informative caption so that a reader can understand the figure and its main conclusion without needing to search through the surrounding text.

7. Always perform sanity checks and compare against simple baselines. Strong results are much more convincing when benchmarked against naive alternatives.

8. Whenever possible, include an ablation study that tests the robustness of your method to changes in key hyperparameters or model components.

9. Use consistent and informative section headings. The reader should be able to understand the flow of the paper from the section titles alone.

10. Include a clear problem statement and motivation early on. Readers should understand what you are solving, why it matters, and how your approach is different or better.

11. Use notation consistently. Define all symbols and mathematical terms when they are first introduced, and reuse them consistently. If there are many variables, consider including a notation table.

12. Upload your code to a Git repository and provide the link in the paper, or include the code with your submission.

13. Clearly distinguish between results that are final, results that are preliminary, and experiments that are still in progress.

14. Present negative results if they are informative. Understanding what did not work is often just as valuable as understanding what worked.

15. Focus on communicating the main ideas and findings rather than overwhelming the audience with technical details.

## 7. Suggested Final Presentation Slide Checklist

A strong final presentation will typically contain slides covering:

1. Title, authors, and project acronym, if applicable.
2. Motivation and research question.
3. Related literature and contribution.
4. Data description.
5. Methodology.
6. Agentic AI workflow.
7. Main empirical results.
8. Baselines and comparisons.
9. Robustness checks or ablations.
10. Limitations.
11. What remains to be completed before the final report.
12. Possible future work or submission plans.

## 8. Suggested Project Status Slide

Please consider including a final slide titled *Project Status Overview*, with three parts: **Completed**, **In Progress**, and **Remaining Before Final Submission**. This will help clarify which parts of the project are already mature and which parts are still exploratory.
