# Java 学习代码与 Swing 小项目

整理自本地学习目录，包含 **27 个 Java 源文件**。按课程模块保留原有
package、类名及注释，便于对照学习；不依赖第三方 Java 库。

| 模块 | 内容 | 示例入口 |
|---|---|---|
| day01-helloworld | HelloWorld、字面量、变量 | `DataType.HelloWorld` |
| day02-basic | 类型转换、分支循环、方法、Scanner、五子棋 | `Type.TypeDemo`、`ChessGame.GomokuGame` |
| day03-class | 抽象类、接口、匿名内部类、枚举、单例、Lambda 与方法引用 | `interfacedemo.Test`、`lambdademo.lambda` |
| day04-API | String、验证码生成、ArrayList | `arraylist.ArrayListDemo`、`stringdemo.StringDemp2` |
| stone-maze | 4×4 数字华容道，方向键移动、步数显示、重新开始 | `stonedemo.App` |

## 编译与运行

需要 **JDK 17 或更新版本**。本地验证使用 JDK 21.0.12，编译目标为 Java 17。
不要求 Maven/Gradle；Windows 使用 PowerShell，跨平台 CI 使用 PowerShell 7。
以下命令从仓库根目录运行：

```powershell
# 编译全部模块并运行非交互示例检查
./JAVA/build.ps1 -Smoke

# 运行指定示例
./JAVA/build.ps1 -Module day03-class -MainClass interfacedemo.Test

# 交互输入示例
./JAVA/build.ps1 -Module day04-API -MainClass stringdemo.StringDemo1

# 两个图形界面程序：需要桌面图形环境
./JAVA/build.ps1 -Module day02-basic -MainClass ChessGame.GomokuGame
./JAVA/build.ps1 -Module stone-maze -MainClass stonedemo.App
```

脚本自动使用 `JAVA` 作为运行目录，保证华容道的图片相对路径正确。
运行记录保存在 `stone-maze/src/data/data.txt`，不会上传。
编译产物位于各模块 `build/classes`，同样不会提交。

也可以手动编译，例如：

```bash
javac -encoding UTF-8 --release 17 -d JAVA/day01-helloworld/build/classes JAVA/day01-helloworld/src/DataType/*.java
java -cp JAVA/day01-helloworld/build/classes DataType.HelloWorld
```

IntelliJ IDEA 中将各模块 `src` 标记为 Sources Root。运行华容道时把
Working directory 设为仓库的 `JAVA` 目录；使用脚本则不需要手工设置。

## 验证范围与局限性

自动检查编译全部源码、运行 11 个无需输入的控制台入口，并验证华容道
18 张必要图片存在。交互输入和两个 Swing 游戏需要手工操作，不能将
编译通过理解为已完整验证游戏规则。华容道随机打乱的可解性逻辑、重开
后的状态复位等仍是后续改进点；本次同步保留学习代码原有行为。

`.idea`、`.iml`、`out`、`.class` 及旧游戏运行记录不纳入源码发布。
此前误跟踪的 IDE 工作区配置仅从 Git 索引清理，本地备份和原始学习目录保留。
