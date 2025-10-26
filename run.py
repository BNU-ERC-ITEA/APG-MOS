import os
from bin.inference import inference, load_model
import warnings
from tqdm import tqdm 

warnings.filterwarnings("ignore")

def process_wav_files(input_dir, output_file, config_path, checkpoint_path):
    """
    :param input_dir: input speech audio dir (16khz, wav)
    :param output_file: output file for APG-MOS prediction results
    """
    if not os.path.isdir(input_dir):
        print(f"dir {input_dir} does not exists")
        return

    file_list = os.listdir(input_dir)
    model = load_model(config_path, checkpoint_path)

    with open(output_file, 'w', encoding='utf-8') as f:
        for filename in tqdm(file_list, desc="Processing files", unit="file"):
            if filename.endswith('.wav'):
                file_path = os.path.join(input_dir, filename)
                result = inference(file_path, model)

                f.write(f"{filename}: {result}\n")

    print("APG-MOS has successfully predicted MOS for all files. See the result in", output_file)

if __name__ == "__main__":

    input_directory = 'input'
    output_file_path = 'output/result.txt'
    checkpoint_path = 'checkpoints/checkpoint.pkl'
    config_path = 'configs/config.yaml'
    process_wav_files(input_directory, output_file_path, config_path, checkpoint_path)