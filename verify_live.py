"""Run from repo root after copying at least one real checkpoint and obtaining CIFAR-10."""
import argparse
from backend import experiment, service
from frontend import adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=tuple(service.MODEL_NAMES), default='clean')
    args = parser.parse_args()
    path = service.checkpoint_path(args.model)
    if path is None:
        parser.error(f'No checkpoint for {args.model}. See models/README.md.')
    samples = adapter.list_samples(experiment)
    sample = next(iter(samples.values()))
    print(f'Checkpoint: {path.name}; sample: {sample["id"]} ({sample["true_label"]})')
    for attack, alpha, iterations in [('FGSM', None, None), ('PGD', 2, 10)]:
        result = adapter.run_experiment(experiment, sample['preview'], args.model,
                                        attack, 8, alpha, iterations, true_label=sample['true_label'])
        assert result['true_label'] == sample['true_label']
        assert result['linf'] <= 8/255 + 1e-5
        print(f'{attack}: {result["original_label"]} ({result["original_confidence"]:.2%}) -> '
              f'{result["adversarial_label"]} ({result["adversarial_confidence"]:.2%}); '
              f'L_inf={result["linf"]*255:.3f}/255')
    print('Live smoke checks passed (single image, not a full benchmark).')


if __name__ == '__main__':
    main()
