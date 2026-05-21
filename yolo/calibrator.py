import glob
import json
import argparse
import cv2 as cv
import numpy as np
from tqdm import tqdm
import os
from ultralytics import YOLO


class FisheyeCalibrator:
    def __init__(self, chessboard_size=(8, 8), square_size=30):
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.K = np.zeros((3, 3))
        self.D = np.zeros((4, 1))

    def calibrate(self, image_dir, show_detections=False):
        criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.1)

        objp = np.zeros((1, self.chessboard_size[0] * self.chessboard_size[1], 3), np.float32)
        objp[0, :, :2] = (
            np.mgrid[0:self.chessboard_size[0], 0:self.chessboard_size[1]]
            .T.reshape(-1, 2) * self.square_size
        )

        # Collect image paths
        images = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            images.extend(glob.glob(os.path.join(image_dir, ext)))
        images = sorted(images)

        if len(images) == 0:
            raise ValueError(f"No images found in {image_dir}")

        print(f"Found {len(images)} images in {image_dir}")

        detect_flags = cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE
        calibration_flags = cv.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv.fisheye.CALIB_FIX_SKEW

        # Step 1: detect candidate chessboards
        candidates = []
        img_shape = None

        for fname in images:
            img = cv.imread(fname)
            if img is None:
                print(f"Could not read: {fname}")
                continue

            gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

            ret, corners = cv.findChessboardCorners(gray, self.chessboard_size, detect_flags)
            print(f"Processing: {fname}")
            print(f"  Detection success: {ret}")

            if not ret:
                continue

            corners2 = cv.cornerSubPix(gray, corners, (3, 3), (-1, -1), criteria)

            if show_detections:
                vis = img.copy()
                cv.drawChessboardCorners(vis, self.chessboard_size, corners2, True)
                cv.imshow("Chessboard Detection", vis)
                key = cv.waitKey(0) & 0xFF
                if key == ord('q'):
                    cv.destroyAllWindows()
                    print("Stopped by user during detection review.")
                    break

            candidates.append((fname, objp.copy(), corners2, gray.shape[::-1]))

            if img_shape is None:
                img_shape = gray.shape[::-1]

        if show_detections:
            cv.destroyAllWindows()

        print(f"\nDetected candidate images: {len(candidates)}")

        if len(candidates) < 5:
            raise ValueError("Not enough detected checkerboard images for calibration.")

        # Step 2: incrementally keep only stable frames
        good_objpoints = []
        good_imgpoints = []
        good_files = []

        for fname, op, ip, shape in candidates:
            trial_objpoints = good_objpoints + [op]
            trial_imgpoints = good_imgpoints + [ip]

            # seed the set with first few frames
            if len(trial_objpoints) < 5:
                good_objpoints.append(op)
                good_imgpoints.append(ip)
                good_files.append(fname)
                print(f"Seed accepted: {fname}")
                continue

            K_trial = np.zeros((3, 3))
            D_trial = np.zeros((4, 1))

            try:
                rms_trial, _, _, _, _ = cv.fisheye.calibrate(
                    trial_objpoints,
                    trial_imgpoints,
                    img_shape,
                    K_trial,
                    D_trial,
                    None,
                    None,
                    calibration_flags,
                    (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
                )

                good_objpoints.append(op)
                good_imgpoints.append(ip)
                good_files.append(fname)
                print(f"Accepted: {fname} | current RMS = {rms_trial:.4f}")

            except cv.error:
                print(f"Rejected unstable frame: {fname}")

        print(f"\nFinal usable calibration images: {len(good_files)}")

        if len(good_objpoints) < 5:
            raise ValueError("Too few stable calibration images after filtering.")

        # Step 3: final calibration on filtered set
        rms, K, D, rvecs, tvecs = cv.fisheye.calibrate(
            good_objpoints,
            good_imgpoints,
            img_shape,
            self.K,
            self.D,
            None,
            None,
            calibration_flags,
            (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
        )

        self.K = K
        self.D = D

        print("\nCalibration complete")
        print("Calibration RMS error:", rms)
        print("Usable files:")
        for f in good_files:
            print(f"  {f}")

        return rms

    def save_calibration(self, filename, sensorW=5.54, sensorH=5.54, focal=1.38, imgrows=2992, imgcols=2992):
        calibration_data = {
            "sensorW": sensorW,
            "sensorH": sensorH,
            "focal": focal,
            "imgrows": imgrows,
            "imgcols": imgcols,
            "K": self.K.tolist(),
            "D": self.D.tolist()
        }
        with open(filename, 'w') as f:
            json.dump(calibration_data, f, indent=4)

    def load_calibration(self, filename):
        with open(filename, 'r') as f:
            calibration_data = json.load(f)
            self.K = np.array(calibration_data['K'])
            self.D = np.array(calibration_data['D'])


class FisheyeUndistorter:
    @staticmethod
    def undistort_image(image, K, D, balance=1):
        h, w = image.shape[:2]
        new_K = cv.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, (w, h), np.eye(3), balance=balance
        )
        map1, map2 = cv.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, (w, h), cv.CV_16SC2
        )
        undistorted = cv.remap(
            image, map1, map2, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT
        )
        return undistorted

    @staticmethod
    def process_video(input_path, output_path, K, D):
        model = YOLO("yolo11n.pt")
        cap = cv.VideoCapture(input_path)

        frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv.CAP_PROP_FPS))
        if fps <= 0:
            fps = 30

        out = cv.VideoWriter(
            output_path,
            cv.VideoWriter_fourcc(*'mp4v'),
            fps,
            (frame_width, frame_height)
        )

        fc = 0
        for _ in tqdm(range(frame_count), desc="Processing Frames"):
            ret, frame = cap.read()
            if not ret:
                break

            undistorted_frame = FisheyeUndistorter.undistort_image(frame, K, D)

            # inference = model(undistorted_frame)
            # for detection in inference[0].boxes:
            #     if detection.cls == 0:
            #         cv.imwrite(f"fisheye_images_with_person/frame{fc}_with_person.png", cv.resize(undistorted_frame, (640, 640)))

            fc += 1
            out.write(undistorted_frame)

        cap.release()
        out.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fisheye Camera Calibration and Undistortion")
    parser.add_argument('--calibrate', action='store_true', help="Perform calibration")
    parser.add_argument('--image_dir', type=str, help="Directory containing chessboard images")
    parser.add_argument('--save_calibration', type=str, help="Path to save calibration data")
    parser.add_argument('--load_calibration', type=str, help="Path to load calibration data")
    parser.add_argument('--undistort_image', type=str, help="Path to input image folder for undistortion")
    parser.add_argument('--undistort_video', type=str, help="Path to input video for undistortion")
    parser.add_argument('--output_path', type=str, help="Path to save output image(s) or video")
    parser.add_argument('--show_detections', action='store_true', help="Show detected chessboard corners before calibration")
    args = parser.parse_args()

    calibrator = FisheyeCalibrator()

    if args.calibrate:
        if not args.image_dir:
            print("Error: --image_dir is required for calibration.")
            exit(1)

        calibrator.calibrate(args.image_dir, show_detections=args.show_detections)

        if args.save_calibration:
            calibrator.save_calibration(args.save_calibration)

    if args.load_calibration:
        calibrator.load_calibration(args.load_calibration)

    if args.undistort_image:
        if not args.output_path:
            print("Error: --output_path is required for saving the undistorted image.")
            exit(1)

        os.makedirs(args.output_path, exist_ok=True)

        images = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            images.extend(glob.glob(os.path.join(args.undistort_image, ext)))

        imag_count = 0
        for fname in images:
            image = cv.imread(fname)
            if image is None:
                continue
            undistorted = FisheyeUndistorter.undistort_image(image, calibrator.K, calibrator.D)
            filename = f'{args.output_path}/{imag_count}_undistorted.png'
            cv.imwrite(filename, cv.resize(undistorted, (640, 640)))
            imag_count += 1

    if args.undistort_video:
        if not args.output_path:
            print("Error: --output_path is required for saving the undistorted video.")
            exit(1)

        FisheyeUndistorter.process_video(args.undistort_video, args.output_path, calibrator.K, calibrator.D)
