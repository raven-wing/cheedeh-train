"""Entry point: print available scripts and their purpose."""


def main():
    print(
        "Gesture classification prototype — available scripts:\n"
        "\n"
        "  explore.py             Load data, print stats, save axis/magnitude plots\n"
        "  evaluate.py            Train on train*/ dirs, test on test/, print metrics\n"
        "  experiment.py          Sweep SVM/RF hyperparams, resolutions, feature subsets\n"
        "  experiment_combined.py Test combined best configs from the sweep results\n"
        "  export_onnx.py         Export StandardScaler+SVC pipeline to gesture_classifier.onnx\n"
        "\n"
        "Run any script with:\n"
        "  MPLBACKEND=Agg uv run python <script>.py\n"
    )


if __name__ == "__main__":
    main()
