import runpod
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

# Global variables for model and tokenizer
model = None
tokenizer = None

def load_model():
    """Load the Text2SQL model and tokenizer"""
    global model, tokenizer
    
    try:
        print("Loading model...")
        model_name = "MahendraMedapati27/Text2SQL_Model"
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        # Load model with optimizations for inference
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        
        # Set model to evaluation mode
        model.eval()
        
        print("Model loaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def generate_sql(prompt, max_length=256, temperature=0.1, top_p=0.9):
    """Generate SQL query from natural language prompt"""
    
    if model is None or tokenizer is None:
        return {"error": "Model not loaded"}
    
    try:
        # Format the prompt (adjust based on how your model was trained)
        # Common formats for Text2SQL models:
        formatted_prompt = f"### Human: {prompt}\n### Assistant:"
        # OR: formatted_prompt = f"Question: {prompt}\nSQL:"
        # OR: formatted_prompt = f"Convert this question to SQL: {prompt}\nSQL Query:"
        
        # Tokenize the input
        inputs = tokenizer(
            formatted_prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=512
        )
        
        # Move inputs to the same device as model
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True if temperature > 0 else False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                num_return_sequences=1,
                repetition_penalty=1.1
            )
        
        # Decode the generated response
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the generated part (remove the input prompt)
        sql_query = generated_text.replace(formatted_prompt, "").strip()
        
        return {"sql_query": sql_query}
        
    except Exception as e:
        return {"error": f"Generation error: {str(e)}"}

def handler(event):
    """Main RunPod serverless handler function"""
    
    try:
        # Get input parameters
        input_data = event.get("input", {})
        
        # Required parameter
        prompt = input_data.get("prompt", "").strip()
        if not prompt:
            return {
                "error": "Missing required parameter 'prompt'",
                "status": "failed"
            }
        
        # Optional parameters with defaults
        max_length = input_data.get("max_length", 256)
        temperature = input_data.get("temperature", 0.1)
        top_p = input_data.get("top_p", 0.9)
        
        # Validate parameters
        if max_length > 512:
            max_length = 512
        if temperature < 0 or temperature > 2:
            temperature = 0.1
        if top_p < 0 or top_p > 1:
            top_p = 0.9
        
        # Generate SQL
        result = generate_sql(
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p
        )
        
        if "error" in result:
            return {
                "error": result["error"],
                "status": "failed"
            }
        
        return {
            "sql_query": result["sql_query"],
            "input_prompt": prompt,
            "parameters": {
                "max_length": max_length,
                "temperature": temperature,
                "top_p": top_p
            },
            "status": "success"
        }
        
    except Exception as e:
        return {
            "error": f"Handler error: {str(e)}",
            "status": "failed"
        }

# Initialize model when the serverless function starts
if __name__ == "__main__":
    print("Starting Text2SQL model...")
    
    if load_model():
        print("Model loaded, starting RunPod serverless...")
        runpod.serverless.start({"handler": handler})
    else:
        print("Failed to load model. Exiting...")
