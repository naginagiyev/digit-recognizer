import torch
import torch.nn as nn

class EnsembleModel(nn.Module):
    def __init__(self, modelPaths: list[str]):
        super().__init__()
        self.models = nn.ModuleList([
            torch.jit.load(path) for path in modelPaths
        ])

    def forward(self, x):
        outputList = [
            torch.softmax(model(x), dim=1)
            for model in self.models
        ]
        stackedOutputs = torch.stack(outputList, dim=0)
        avgProbs = stackedOutputs.mean(dim=0)
        return avgProbs

modelPaths = [
    "./path/to/your/models/modelv1.ptl",
    "./path/to/your/models/modelv2.ptl",
    "./path/to/your/models/modelv3.ptl",
]

ensembleModel = EnsembleModel(modelPaths)
ensembleModel.eval()

scriptedModel = torch.jit.script(ensembleModel)
scriptedModel.save("./path/to/your/models/ensemble.ptl")