from huggingface_hub import HfApi

print("Dang tai len")
HfApi().upload_folder(
    folder_path="fake-news-hf",
    repo_id="Giramini/Fake-news-detector",
    repo_type="space",
    ignore_patterns=[".cache/**", "README.md", ".gitattributes"],
)
print("Tai len xong")