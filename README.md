# Face Recognition Project

A local web app that recognises faces, shows which way the head is turned, and tries to check if the face is a real person or a photo.

Made for learning. Not for real identity checks.

## Background

- **Old version (2025):** a five-person class project for Introduction to Computer Science at Yuan Ze University. Teammates built the face recognition, the head pose detection, the interface design and the testing. I combined the parts and built the web app, the logging and the liveness check.
- **New version (2026):** my own rebuild, made with AI tools in December 2026.

## Known limitations

- **A photo can still pass the live check.** In my own tests, a photo held in front of the camera was accepted as a real person, in both the old and the new version.
- Accuracy and speed have not been measured.

## Old version vs new version

| | Old version | New version |
| :--- | :--- | :--- |
| Web app | Several separate pages | One page with tabs |
| Head direction | Left, right or straight | Left, right, up or down, with angles |
| Live check | Looks for movement. A photo can pass | Looks at blinks, small head movements and image texture. A photo can still pass |
| Adding a person | Stop the app, take photos, rebuild, restart | Add a person in the browser |
| Logs | Saved to a database | Saved to a database, can be exported as CSV |

## What the new version does

- **Live:** recognises faces from the camera and shows head direction and the live check result.
- **Challenge mode:** asks you to blink, turn your head or smile. Not yet tested with a photo.
- **Add people:** with the camera or by uploading photos.
- **Photo check:** finds faces in a photo, or compares two photos.
- **Logs:** shows past results and exports them as CSV.

Built with InsightFace (`buffalo_l`), ONNX Runtime and Flask. It runs on the CPU, and uses CoreML (Mac) or CUDA (NVIDIA) for some models when they are available.

## How to run

Requires Python 3.9 or newer.

```bash
git clone https://github.com/fjhfelix/facerecognitionproject.git
cd facerecognitionproject
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8080 in your browser. The first run downloads the `buffalo_l` model.

## Privacy

Faces are processed on your own computer. Face photos (`dataset/`), face data (`models/*.pickle`) and logs (`logs/`) are listed in `.gitignore`, so they are not uploaded to GitHub.

## Author

Felix Pham (范家豪), Informatics, Yuan Ze University

GitHub: [@fjhfelix](https://github.com/fjhfelix) · Email: phiphi.pham@outlook.com
