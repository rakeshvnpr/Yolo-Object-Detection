
import cv2
import csv
import time
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from ultralytics import YOLO

# ---------------- CONFIGURATION ----------------

MODEL_NAME = "yolo26n.pt"
CONFIDENCE = 0.25

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input_images"
VIDEO_DIR = BASE_DIR / "videos"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load YOLO model
print("Loading YOLO model...")
model = YOLO(MODEL_NAME)
print("YOLO model loaded successfully!")


# ---------------- IMAGE DETECTION ----------------

def detect_images():

    print("\nStarting image detection...")

    image_files = []
    for extension in ["*.jpg", "*.jpeg", "*.png", "*.webp"]:
        image_files.extend(INPUT_DIR.glob(extension))

    if not image_files:
        print("No images found in input_images folder.")
        return

    report_path = OUTPUT_DIR / "detection_report.csv"

    with open(report_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)
        writer.writerow([
            "Image Name",
            "Object Name",
            "Confidence"
        ])

        for image_path in image_files:

            print(f"\nProcessing: {image_path.name}")

            results = model.predict(
                source=str(image_path),
                conf=CONFIDENCE,
                verbose=False
            )

            result = results[0]
            annotated_image = result.plot()

            output_path = OUTPUT_DIR / f"detected_{image_path.name}"
            cv2.imwrite(str(output_path), annotated_image)

            for box in result.boxes:

                class_id = int(box.cls[0])
                object_name = model.names[class_id]
                confidence = float(box.conf[0])

                writer.writerow([
                    image_path.name,
                    object_name,
                    round(confidence, 3)
                ])

                print(
                    f"Detected: {object_name} "
                    f"| Confidence: {confidence:.2f}"
                )

    print("\nImage detection completed!")
    print(f"Detection report saved: {report_path}")


# ---------------- VIDEO / WEBCAM DETECTION ----------------

def detect_video(video_source=0, webcam=False):

    if webcam:
        source = 0
        output_name = "webcam_detection.mp4"
        print("\nStarting webcam detection...")
    else:
        source = str(video_source)
        output_name = "video_detection.mp4"
        print(f"\nStarting video detection: {source}")

        if not Path(source).exists():
            print("Video file not found!")
            print("Place your video inside the videos folder.")
            return

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Could not open video or webcam.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_video = OUTPUT_DIR / output_name

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps,
        (width, height)
    )

    frame_report = OUTPUT_DIR / (
        "webcam_frame_analytics.csv"
        if webcam else "video_frame_analytics.csv"
    )

    summary_report = OUTPUT_DIR / (
        "webcam_analytics_summary.csv"
        if webcam else "video_analytics_summary.csv"
    )

    class_total = Counter()
    class_frames = Counter()
    tracked_ids = defaultdict(set)

    frame_number = 0
    total_detections = 0
    peak_objects = 0

    start_time = time.time()

    with open(
        frame_report,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "Frame Number",
            "Timestamp Seconds",
            "Objects Detected",
            "Class Counts",
            "Object Names"
        ])

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame_number += 1

            # YOLO object tracking
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=CONFIDENCE,
                verbose=False
            )

            result = results[0]

            annotated_frame = result.plot()

            frame_counts = Counter()
            object_names = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(box.cls[0])
                    object_name = model.names[class_id]

                    confidence = float(box.conf[0])

                    frame_counts[object_name] += 1
                    class_total[object_name] += 1
                    object_names.append(object_name)

                    # Collect tracking IDs when available
                    if box.id is not None:
                        track_id = int(box.id[0])
                        tracked_ids[object_name].add(track_id)

            objects_detected = sum(frame_counts.values())

            total_detections += objects_detected
            peak_objects = max(peak_objects, objects_detected)

            for object_name in frame_counts:
                class_frames[object_name] += 1

            timestamp = frame_number / fps

            writer.writerow([
                frame_number,
                round(timestamp, 2),
                objects_detected,
                str(dict(frame_counts)),
                ", ".join(object_names)
            ])

            # Display information on video
            cv2.putText(
                annotated_frame,
                f"Frame: {frame_number}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Objects: {objects_detected}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            video_writer.write(annotated_frame)

            cv2.imshow("YOLO Object Detection", annotated_frame)

            # Press Q to stop
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Detection stopped by user.")
                break

            if not webcam and frame_number % 50 == 0:
                print(f"Processed {frame_number} frames...")

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()

    processing_time = time.time() - start_time
    video_duration = frame_number / fps if fps else 0
    average_processing_fps = (
        frame_number / processing_time
        if processing_time > 0 else 0
    )

    # Save summary analytics
    with open(
        summary_report,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "Class Name",
            "Total Detection Appearances",
            "Approx Unique Tracked Objects",
            "Frames Detected"
        ])

        for object_name in sorted(class_total):

            writer.writerow([
                object_name,
                class_total[object_name],
                len(tracked_ids[object_name]),
                class_frames[object_name]
            ])

    print("\n========== VIDEO ANALYTICS ==========")
    print(f"Frames processed: {frame_number}")

    if not webcam and total_frames > 0:
        print(f"Total video frames: {total_frames}")

    print(f"Video duration: {video_duration:.2f} seconds")
    print(f"Processing time: {processing_time:.2f} seconds")
    print(f"Average processing FPS: {average_processing_fps:.2f}")
    print(f"Total detection appearances: {total_detections}")
    print(f"Peak objects in one frame: {peak_objects}")

    print("\nObject-wise results:")

    for object_name in sorted(class_total):
        print(
            f"{object_name}: "
            f"{class_total[object_name]} appearances, "
            f"{len(tracked_ids[object_name])} approximate tracked IDs"
        )

    print("\nOutput video:", output_video)
    print("Frame analytics:", frame_report)
    print("Summary analytics:", summary_report)
    print("=====================================")


# ---------------- MAIN PROGRAM ----------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="YOLO26 Object Detection and Analytics"
    )

    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Start live webcam detection"
    )

    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Video file path"
    )

    args = parser.parse_args()

    if args.webcam:
        detect_video(webcam=True)

    elif args.video:
        detect_video(video_source=args.video)

    else:
        detect_images()
