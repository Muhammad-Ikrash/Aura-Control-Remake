# AI Gesture Controller

Real-time AI system converting human poses to racing game controls.

## Environment Setup

1. **Install dependencies:**
   \`\`\`bash
   cd "Proj Remake/gesture-controller"
   pip install -r requirements.txt
   \`\`\`

2. **Install ViGEmBus Driver for Controller Emulation:**
   Follow instructions at [ViGEmBus](https://vigembusdriver.com) to allow gamepad emulation on Windows.

## Execution Order

1. **Data Collection:**
   Run the data collection script to create your training dataset using your webcam.
   \`\`\`bash
   python scripts/collect_data.py
   \`\`\`
   Note: It captures 300 sequences (30 frames each) for \`left\`, \`right\`, \`accelerate\`, \`brake\`, \`neutral\`. Press 'q' to stop early.

2. **Train the Model:**
   Train the LSTM model on the collected data. The best model will be saved automatically.
   \`\`\`bash
   python scripts/train_model.py
   \`\`\`

3. **Real-time Inference:**
   Run the live webcam inference that will map the detected poses directly to realistic simulated controller inputs using vgamepad.
   \`\`\`bash
   python scripts/realtime_control.py
   \`\`\`