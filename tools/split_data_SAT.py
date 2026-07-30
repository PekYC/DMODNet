#!/usr/bin/env python3
"""Process new_data/for_training into new_data/train patches and targets.

For each numeric sequence folder under new_data/for_training/:
  - read images from img/
  - read MOT metadata from mot/<seq_id>.txt
  - create Pascal VOC XML files under new_data/train/annotations/<seq_id>/
  - split frames into patches with configurable patch size and interval
  - copy patch images into new_data/train/train/inputs/<patch_name>/
  - create a black target image from the target frame bounding boxes under new_data/train/train/target/<patch_name>_mask.png
"""

import argparse
import os
import re
import shutil
from pathlib import Path
from xml.dom.minidom import parseString
from xml.etree.ElementTree import Element, SubElement, tostring

try:
    from PIL import Image
except ImportError:
    raise ImportError('Pillow is required. Install it with: pip install pillow')


def prettify_xml(elem):
    rough_string = tostring(elem, 'utf-8')
    reparsed = parseString(rough_string)
    return reparsed.toprettyxml(indent='  ')


def natural_sort_key(value):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(value))]


def clamp(value, min_value, max_value):
    return max(min_value, min(max_value, int(value)))


def parse_mot_file(mot_path):
    frame_boxes = {}
    with mot_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            items = [item.strip() for item in line.split(',') if item.strip()]
            if len(items) < 6:
                continue

            try:
                frame_id = int(round(float(items[0])))
                left = float(items[2])
                top = float(items[3])
                width = float(items[4])
                height = float(items[5])
            except ValueError:
                continue

            frame_boxes.setdefault(frame_id, []).append((left, top, width, height))

    return frame_boxes


def create_voc_xml(image_name, img_width, img_height, depth, boxes, output_path, class_name='car'):
    annotation = Element('annotation')
    SubElement(annotation, 'folder').text = 'JPEGImages'
    SubElement(annotation, 'filename').text = image_name

    size = SubElement(annotation, 'size')
    SubElement(size, 'width').text = str(img_width)
    SubElement(size, 'height').text = str(img_height)
    SubElement(size, 'depth').text = str(depth)

    for left, top, width, height in boxes:
        xmin = clamp(left, 0, img_width)
        ymin = clamp(top, 0, img_height)
        xmax = clamp(left + width, 0, img_width)
        ymax = clamp(top + height, 0, img_height)

        if xmax <= xmin or ymax <= ymin:
            continue

        obj = SubElement(annotation, 'object')
        SubElement(obj, 'name').text = class_name
        SubElement(obj, 'pose').text = 'Unspecified'
        SubElement(obj, 'truncated').text = '0'
        SubElement(obj, 'difficult').text = '0'

        bndbox = SubElement(obj, 'bndbox')
        SubElement(bndbox, 'xmin').text = str(xmin)
        SubElement(bndbox, 'ymin').text = str(ymin)
        SubElement(bndbox, 'xmax').text = str(xmax)
        SubElement(bndbox, 'ymax').text = str(ymax)

    output_path.write_text(prettify_xml(annotation), encoding='utf-8')


def build_target_image(image_path, xml_path, output_path):
    with Image.open(image_path) as source_img:
        width, height = source_img.size
        target_img = Image.new('RGB', (width, height), color=(0, 0, 0))

        if xml_path.exists():
            import xml.etree.ElementTree as ET
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for obj in root.findall('object'):
                bndbox = obj.find('bndbox')
                if bndbox is None:
                    continue
                try:
                    xmin = int(float(bndbox.find('xmin').text))
                    ymin = int(float(bndbox.find('ymin').text))
                    xmax = int(float(bndbox.find('xmax').text))
                    ymax = int(float(bndbox.find('ymax').text))
                except Exception:
                    continue

                xmin = clamp(xmin, 0, width)
                ymin = clamp(ymin, 0, height)
                xmax = clamp(xmax, 0, width)
                ymax = clamp(ymax, 0, height)

                if xmax <= xmin or ymax <= ymin:
                    continue

                crop = source_img.crop((xmin, ymin, xmax, ymax))
                target_img.paste(crop, (xmin, ymin))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        target_img.save(output_path)


def process_sequence(sequence_path, output_base, patch_size, interval, target_idx, class_name='car'):
    seq_id = sequence_path.name
    img_dir = sequence_path / 'img'
    mot_dir = sequence_path / 'mot'
    mot_file = mot_dir / f'{seq_id}.txt'

    if not img_dir.exists() or not mot_file.exists():
        print(f'⚠️  Skipping {seq_id}: missing img/ or MOT file')
        return 0

    images = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'}],
        key=lambda p: natural_sort_key(p.name)
    )
    if not images:
        print(f'⚠️  Skipping {seq_id}: no images found in {img_dir}')
        return 0

    with Image.open(images[0]) as im:
        img_width, img_height = im.size
        img_depth = len(im.getbands())

    xml_output_dir = output_base / 'annotations' / seq_id
    xml_output_dir.mkdir(parents=True, exist_ok=True)

    frame_boxes = parse_mot_file(mot_file)
    for frame_id, boxes in frame_boxes.items():
        xml_name = f'{frame_id:06d}.xml'
        xml_path = xml_output_dir / xml_name
        image_name = f'{frame_id:06d}{images[0].suffix.lower()}'
        create_voc_xml(image_name, img_width, img_height, img_depth, boxes, xml_path, class_name=class_name)

    window_span = (patch_size - 1) * interval + 1
    if len(images) < window_span:
        print(f'⚠️  Sequence {seq_id} has only {len(images)} frames; needs {window_span} for patch generation')
        return 0

    inputs_dir = output_base / 'train' / 'inputs'
    targets_dir = output_base / 'train' / 'target'
    patch_count = 0

    for start_index in range(0, len(images) - window_span + 1):
        patch_frames = [images[start_index + j * interval] for j in range(patch_size)]

        if target_idx < 0:
            target_frame_index = patch_size + target_idx
        else:
            target_frame_index = target_idx

        if target_frame_index < 0 or target_frame_index >= patch_size:
            raise ValueError('target_idx is out of range for patch_size')

        patch_count += 1
        patch_name = f'patch_{seq_id}_{patch_count:05d}'
        patch_dir = inputs_dir / patch_name
        patch_dir.mkdir(parents=True, exist_ok=True)

        for frame_path in patch_frames:
            shutil.copy2(frame_path, patch_dir / frame_path.name)

        target_frame = patch_frames[target_frame_index]
        target_xml = xml_output_dir / f'{target_frame.stem}.xml'
        target_output = targets_dir / f'{patch_name}_mask.png'
        build_target_image(target_frame, target_xml, target_output)

    print(f'✅ {seq_id}: created {patch_count} patches')
    return patch_count


def find_sequence_folders(source_dir):
    return sorted(
        [p for p in source_dir.iterdir() if p.is_dir() and p.name.isdigit()],
        key=lambda p: int(p.name)
    )


def main():
    parser = argparse.ArgumentParser(description='Convert new_data/for_training MOT sequences into train patches and mask targets.')
    parser.add_argument('--source', default='new_data/for_testing', help='Source folder containing sequence subfolders')
    parser.add_argument('--output', default='new_data/test_15_2', help='Output base folder')
    parser.add_argument('--patch-size', type=int, default=15, help='Number of frames per patch')
    parser.add_argument('--interval', type=int, default=2, help='Frame interval inside each patch')
    parser.add_argument('--target-idx', type=int, default=-1, help='Index within patch used for target image (0-based or negative from end)')
    parser.add_argument('--max-seqs', type=int, default=0, help='Process at most this many sequences (0 = all)')
    parser.add_argument('--dry-run', action='store_true', help='List sequences without writing output')
    args = parser.parse_args()

    source_dir = Path(args.source)
    output_base = Path(args.output)
    output_base.mkdir(parents=True, exist_ok=True)

    sequences = find_sequence_folders(source_dir)
    if args.max_seqs > 0:
        sequences = sequences[: args.max_seqs]

    if not sequences:
        print(f'No sequence folders found under {source_dir}')
        return

    print(f'Found {len(sequences)} sequences. patch_size={args.patch_size}, interval={args.interval}, target_idx={args.target_idx}')

    total_patches = 0
    for seq_path in sequences:
        if args.dry_run:
            print(f'[dry-run] would process: {seq_path.name}')
            continue
        total_patches += process_sequence(
            seq_path,
            output_base,
            patch_size=args.patch_size,
            interval=args.interval,
            target_idx=args.target_idx,
        )

    if not args.dry_run:
        print(f'\nFinished. Created {total_patches} total patches.')


if __name__ == '__main__':
    main()

