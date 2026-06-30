# 论文命名方案

## 论文标题

**HAFF-Net: Hierarchical Attention and Frequency Fusion Network for Endometriotic Lesion Detection in Laparoscopic Images**

（备选标题1：Endometriotic Lesion Detection in Laparoscopic Images via Hierarchical Attention and Frequency Fusion）

（备选标题2：A Hierarchical Attention and Frequency-Aware Fusion Approach for Endometriotic Lesion Detection in Laparoscopic Images）

## 方法缩写

**HAFF-Net** (Hierarchical Attention and Frequency Fusion Network)

- **H**: Hierarchical (层次化)
- **A**: Attention (注意力)
- **F**: Frequency (频域)
- **F**: Fusion (融合)
- **Net**: Network (网络)

## 组件命名

### 1. 层次化病灶注意力模块

**完整名称**: Hierarchical Lesion Attention Module

**缩写**: **HLAM**

**子组件**:
- **Local Attention Branch (LAB)**: 局部注意力分支
- **Global Attention Branch (GAB)**: 全局注意力分支  
- **Structural Attention Branch (SAB)**: 结构注意力分支

### 2. 频域感知融合模块

**完整名称**: Frequency-Aware Fusion Module

**缩写**: **FAFM**

**子组件**:
- **High-Frequency Enhancement (HFE)**: 高频增强组件
- **Low-Frequency Preservation (LFP)**: 低频保留组件
- **Adaptive Frequency Fusion (AFF)**: 自适应频域融合组件

## 在论文中的使用示例

### 摘要/引言中首次提及

"We propose **HAFF-Net** (Hierarchical Attention and Frequency Fusion Network), a novel deep learning framework for endometriotic lesion detection in laparoscopic images. The proposed method integrates two key components: the **Hierarchical Lesion Attention Module (HLAM)** and the **Frequency-Aware Fusion Module (FAFM)**."

### 方法部分

"Our **HAFF-Net** architecture consists of three main components: (1) a YOLOv8 backbone for feature extraction, (2) the **HLAM** module for hierarchical feature representation, and (3) the **FAFM** module for frequency domain enhancement."

### 实验部分

"We compare **HAFF-Net** with baseline methods including YOLOv8, YOLOv8 with **HLAM** only, and YOLOv8 with **FAFM** only to demonstrate the effectiveness of each component."

## LaTeX 格式示例

```latex
\title{HAFF-Net: Hierarchical Attention and Frequency Fusion Network for Endometriotic Lesion Detection in Laparoscopic Images}

\author{...}

\begin{abstract}
We propose \textbf{HAFF-Net} (Hierarchical Attention and Frequency Fusion Network), a novel deep learning framework...
\end{abstract}

\section{Method}
\subsection{HAFF-Net Architecture}
Our proposed \textbf{HAFF-Net} consists of...

\subsection{Hierarchical Lesion Attention Module (HLAM)}
The \textbf{HLAM} module...

\subsection{Frequency-Aware Fusion Module (FAFM)}
The \textbf{FAFM} module...
```

