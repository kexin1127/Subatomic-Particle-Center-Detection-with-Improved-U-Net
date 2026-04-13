import json
import os

dataset_json = {
    "name": "Clusters",
    "description": "Simulated cluster detection using heatmap regression",
    "tensorImageSize": "3D",
    "reference": "custom",
    "licence": "MIT",
    "release": "1.0",
    "modality": {
        "0": "grayscale"
    },
    "labels": {
        "0": "background",
        "1": "cluster_center"
    },
    "numTraining": len(os.listdir("../Hongxiang/nnUNet_raw/Dataset999_Clusters/imagesTr")),
    "numTest": 0,
    "training": [
        {
            "image": f"./imagesTr/{f}",
            "label": f"./labelsTr/{f.replace('_0000.nii.gz', '.nii.gz')}"
        }
        for f in sorted(os.listdir("../Hongxiang/nnUNet_raw/Dataset999_Clusters/imagesTr"))
    ],
    "test": []
}

# 保存 json
output_path = "../Hongxiang/nnUNet_raw/Dataset999_Clusters/dataset.json"
with open(output_path, 'w') as f:
    json.dump(dataset_json, f, indent=4)

print("dataset.json 生成完毕！")