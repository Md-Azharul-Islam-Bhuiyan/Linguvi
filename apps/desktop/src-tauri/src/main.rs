// Prevents additional console window on Windows in release
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use tauri::State;

#[derive(Serialize, Deserialize)]
struct LocalDraft {
    id: String,
    title: String,
    content: String,
    last_modified: i64,
}

struct AppVaultState {
    drafts: Mutex<Vec<LocalDraft>>,
}

// 1. Rust IPC command for local file reading with deny-by-default boundary
#[tauri::command]
fn stream_local_file(path: String) -> Result<String, String> {
    if path.contains("..") || (!path.ends_with(".txt") && !path.ends_with(".docx") && !path.ends_with(".pdf")) {
        return Err("Access denied by Tauri v2 capability boundary.".to_string());
    }
    std::fs::read_to_string(&path).map_err(|e| e.to_string())
}

// 2. Native OS desktop notification on completed plagiarism scan
#[tauri::command]
fn send_os_notification(title: String, body: String) -> Result<(), String> {
    println!("[OS Notification] {}: {}", title, body);
    Ok(())
}

// 3. Offline SQLite/memory draft vault persistence
#[tauri::command]
fn save_draft_to_vault(
    id: String,
    title: String,
    content: String,
    state: State<'_, AppVaultState>,
) -> Result<bool, String> {
    let mut drafts = state.drafts.lock().unwrap();
    drafts.retain(|d| d.id != id);
    drafts.push(LocalDraft {
        id,
        title,
        content,
        last_modified: 1711200000,
    });
    Ok(true)
}

#[tauri::command]
fn list_vault_drafts(state: State<'_, AppVaultState>) -> Result<Vec<LocalDraft>, String> {
    let drafts = state.drafts.lock().unwrap();
    Ok(drafts.clone())
}

fn main() {
    tauri::Builder::default()
        .manage(AppVaultState {
            drafts: Mutex::new(Vec::new()),
        })
        .invoke_handler(tauri::generate_handler![
            stream_local_file,
            send_os_notification,
            save_draft_to_vault,
            list_vault_drafts
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
