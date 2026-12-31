# Face Manager

A desktop app that finds faces in your photos, groups them into people, and lets
you search by name or by picture. Created by Henry Bekker.

## Download (Windows 64-bit)

1. Get `FaceManager-windows.zip` from the [latest release](../../releases/latest).
2. Unzip it to a folder you can write to, such as Documents (not Program Files).
3. Run `FaceManager.exe`. Windows may warn that the publisher is unknown:
   choose **More info**, then **Run anyway**.

The first run needs internet to download the face models (about 275 MB).

Your database is kept in the `data` folder beside the exe. To upgrade, unzip the
new version over the old folder.

## Run from source

    pip install -r requirements.txt
    python face_manager.py

## Face model licence

Face detection and recognition use [InsightFace](https://github.com/deepinsight/insightface).
Its code is MIT licensed, but its pretrained models (including `buffalo_l`) are
provided for **non-commercial research purposes only** unless licensed from
InsightFace. The models are not included in this download.

## Privacy

Photos and face data stay on your computer. The app connects to the internet to
download the face models and to check for updates.
