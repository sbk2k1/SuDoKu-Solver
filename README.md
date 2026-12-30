# Sudoku Solver

## About

This application is a Computer Vision Application to detect and solve sudoku puzzles from images.

## Installation

To install Sudoku Solver, follow these steps:

1. Clone the repository:

   ```bash
   git clone https://github.com/sbk2k1/SuDoKu-Solver.git
   cd SuDoKu-Solver
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the app from the project folder, so it can find the `Digit Classification.h5` model:

   ```bash
   python app.py
   ```

4. Open http://localhost:5000 in your browser.

## Usage

- Upload a clear, straight-on photo of a sudoku puzzle, or take one with your webcam.
- If no solution is found, try a sharper picture. The model may have misread a digit.

## Screenshot

![Screenshot 1](./static/Capture.PNG)
_App on Startup_

![Screenshot 2](./static/webcam.PNG)
_Webcam_

## Video

This Project is accompanied by a video tutorial available on YouTube. Watch the video below to get a visual walkthrough:

[<img src="https://img.youtube.com/vi/lUnCptNHJu8/hqdefault.jpg" 
/>](https://youtu.be/lUnCptNHJu8)

## Author

This project is developed and maintained by @sbk2k1.
