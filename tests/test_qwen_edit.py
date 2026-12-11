from common import draw_bbox_on_image, load_bbox_from_txt, make_image_grid
from libcom import QwenEditModel
import argparse
import cv2
import os
import subprocess
import sys

task_name = 'qwen_edit'
model_set = ['photorealistic', 'artistic']


def test_model(model_type, keeplight=False):
    test_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(test_dir, f'{task_name}_source', model_type)
    sample_ids = sorted(name for name in os.listdir(sample_dir)
                        if os.path.isdir(os.path.join(sample_dir, name)))
    if not sample_ids:
        raise ValueError(f'No test samples found in {sample_dir}')
    result_name = 'photorealistic_keeplight' if model_type == 'photorealistic' and keeplight else model_type
    result_dir = os.path.join(test_dir, 'results', task_name, result_name)
    os.makedirs(result_dir, exist_ok=True)
    print(f'begin testing {task_name} | {result_name}...')

    net = QwenEditModel(
        device=0,
        model_type=model_type,
        keeplight=keeplight,
    )
    for sample_id in sample_ids:
        sample = os.path.join(sample_dir, sample_id)
        background = os.path.join(sample, 'background.png')
        foreground = os.path.join(sample, 'foreground.png')
        mask = os.path.join(sample, 'foreground_mask.png')
        bbox = load_bbox_from_txt(os.path.join(sample, 'bbox.txt'))
        result = net(background, foreground, bbox, foreground_mask=mask, random_seed=2511)
        background_with_box = draw_bbox_on_image(
            background, bbox, color=(0, 0, 255), line_width=5
        )
        res_path = os.path.join(result_dir, f'{sample_id}.png')
        grid_img = make_image_grid(
            [background_with_box, foreground, result[0]]
        )
        cv2.imwrite(res_path, grid_img)
        print('save result to ', res_path)

    print(f'end testing {task_name} | {result_name}!\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-type', choices=model_set)
    light_options = parser.add_mutually_exclusive_group()
    light_options.add_argument(
        '--keeplight',
        dest='keeplight',
        action='store_true',
        help='Preserve photorealistic foreground lighting',
    )
    light_options.add_argument(
        '--no-keeplight',
        dest='keeplight',
        action='store_false',
        help='Use the standard photorealistic model',
    )
    parser.set_defaults(keeplight=None)
    args = parser.parse_args()
    if args.model_type and (args.model_type != 'photorealistic' or args.keeplight is not None):
        test_model(args.model_type, keeplight=bool(args.keeplight))
    else:
        for model_type in [args.model_type] if args.model_type else model_set:
            light_settings = [False, True] if model_type == 'photorealistic' and args.keeplight is None else [bool(args.keeplight)]
            for keeplight in light_settings:
                command = [sys.executable, os.path.abspath(__file__), '--model-type', model_type]
                command.append('--keeplight' if keeplight else '--no-keeplight')
                subprocess.run(command, check=True)
