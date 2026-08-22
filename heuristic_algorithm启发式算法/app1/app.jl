module app1
    # Default loaded module
    using TyAppDesigner
    using ObjectOriented

    # User loaded module and file
    using Dates
    using CSV
    using DelimitedFiles
    using Random
    using StatsBase
    using TyOptimization
    using TyGlobalOptimization
    using TyPlot

    @oodef mutable struct App

        # Properties that correspond to app components
        UIFigure::TyAppDesigner.Figure = TyAppDesigner.create_figure()
        Label::TyAppDesigner.Label = TyAppDesigner.create_label()
        DropDown::TyAppDesigner.DropDown = TyAppDesigner.create_dropdown()
        EditField::TyAppDesigner.EditField = TyAppDesigner.create_editfield()
        EditField2::TyAppDesigner.EditField = TyAppDesigner.create_editfield()
        EditField3::TyAppDesigner.EditField = TyAppDesigner.create_editfield()
        EditField4::TyAppDesigner.EditField = TyAppDesigner.create_editfield()
        Button::TyAppDesigner.Button = TyAppDesigner.create_button()
        Button2::TyAppDesigner.Button = TyAppDesigner.create_button()
        Button3::TyAppDesigner.Button = TyAppDesigner.create_button()
        EditField5::TyAppDesigner.EditField = TyAppDesigner.create_editfield()
        TextArea::TyAppDesigner.TextArea = TyAppDesigner.create_textarea()
        Button5::TyAppDesigner.Button = TyAppDesigner.create_button()
        UIAxes::TyAppDesigner.UIAxes = TyAppDesigner.create_uiaxes()

        # Appinfo
        Appname::Module = @__MODULE__
        Appfile::String = @__FILE__
        Environment::String = "designer"

        # Code that executes after component creation

        function StartupFcn(app)
            app.EditField.Value = "崔军"
            app.EditField2.Value = "202466400480"
            app.EditField3.Value = "统计学"
            app.EditField4.Value = string(now())
        end

        # User custom functions
        

        # User custom properties
        cityCoords::Matrix{Float64} = zeros(50, 2)
        cityNames::Vector{String} = String[]

        # Callbacks that handle component events

        # Button5PushedFcn function:Button5
        function Button5PushedFcn(app,event)
            # 1. 弹出文件选择框，自动筛选 CSV 文件
            path = uigetfile(
                "*.csv",  # 只显示 csv 文件
                "请选择城市坐标数据文件 data1.csv"  # 窗口标题
            )

            # 如果用户取消选择，直接退出函数，避免报错
            if path == ""
                return
            end

            # 2. 读取选中的CSV文件
            # 注意：顶部必须有 using DelimitedFiles
            data = readdlm(path, ',', String)

            # 3. 跳过表头，提取数据
            content = data[2:end, :]  # 从第二行开始
            
            # 4. 清洗数据：去除空格
            app.cityNames = [strip(name) for name in content[:, 1]]
            lat_strs = [strip(lat) for lat in content[:, 2]]
            lon_strs = [strip(lon) for lon in content[:, 3]]
            
            # 5. 转换为坐标矩阵
            app.cityCoords = hcat(
                parse.(Float64, lat_strs),
                parse.(Float64, lon_strs)
            )
        end

        # ButtonPushedFcn function:Button
        function ButtonPushedFcn(app,event)


            # ========== 子函数 ==========
            # 路径距离计算
            function calc_dist(tour, D)
                d = 0.0
                m = length(tour)
                for i in 1:m-1
                    d += D[tour[i], tour[i+1]]
                end
                d += D[tour[end], tour[1]]
                return d
            end

            # 固定起点为广州
            function fix_start(tour, st_idx)
                pos = findfirst(==(st_idx), tour)
                if pos === nothing
                    return tour
                end
                fixed = circshift(tour, 1 - pos)
                return fixed
            end

            # 打印路径
            function print_route(route, names)
                for i in 1:length(route)-1
                    print(names[route[i]], " → ")
                end
                println(names[route[end]])
            end

            # ==================== 标准 遗传算法GA ====================
            function tsp_ga_standard(n, D, st_idx, pop_size, max_gen)
                pc = 0.9
                pm = 0.2
                pop = [shuffle(1:n) for _ in 1:pop_size]
                best_d = Inf
                best_route = Int[]

                for gen in 1:max_gen
                    fit = [calc_dist([pop[i]; pop[i][1]], D) for i in 1:pop_size]

                    for i in 1:pop_size
                        if fit[i] < best_d
                            best_d = fit[i]
                            best_route = copy(pop[i])
                        end
                    end

                    sorted_idx = sortperm(fit)
                    elite_num = ceil(Int, pop_size * 0.1)
                    elite = pop[sorted_idx[1:elite_num]]

                    new_pop = []
                    for _ in 1:pop_size
                        a = rand(1:pop_size)
                        b = rand(1:pop_size)
                        winner = pop[a]
                        if fit[b] < fit[a]
                            winner = pop[b]
                        end
                        push!(new_pop, winner)
                    end

                    for i in 1:2:pop_size-1
                        if rand() < pc
                            c1, c2 = crossover_ox(new_pop[i], new_pop[i+1])
                            new_pop[i] = c1
                            new_pop[i+1] = c2
                        end
                    end

                    for i in 1:pop_size
                        if rand() < pm
                            new_pop[i] = mutate_inverse(new_pop[i])
                        end
                    end

                    new_fit = [calc_dist([new_pop[i]; new_pop[i][1]], D) for i in 1:pop_size]
                    worst_idx = sortperm(new_fit, rev=true)[1:elite_num]
                    for (j, idx) in enumerate(worst_idx)
                        new_pop[idx] = elite[j]
                    end

                    pop = new_pop
                end

                best_route = fix_start(best_route, st_idx)
                return best_route, best_d
            end

            # ==================== 标准 粒子群算法PSO ====================
            function tsp_pso_standard(n, D, st_idx, swarm_size, max_gen)
                pos = [shuffle(1:n) for _ in 1:swarm_size]
                pbest = copy(pos)
                pbest_val = [calc_dist([pos[i]; pos[i][1]], D) for i in 1:swarm_size]

                gbest_idx = argmin(pbest_val)
                gbest = copy(pos[gbest_idx])
                best_d = pbest_val[gbest_idx]
                best_route = gbest

                for gen in 1:max_gen
                    for i in 1:swarm_size
                        pos[i] = swap_towards(pos[i], pbest[i], 0.75)
                        pos[i] = swap_towards(pos[i], gbest, 0.25)
                        pos[i] = mutate_inverse(pos[i])

                        curr_val = calc_dist([pos[i]; pos[i][1]], D)
                        if curr_val < pbest_val[i]
                            pbest_val[i] = curr_val
                            pbest[i] = copy(pos[i])
                        end
                    end

                    curr_best_idx = argmin(pbest_val)
                    if pbest_val[curr_best_idx] < best_d
                        best_d = pbest_val[curr_best_idx]
                        gbest = copy(pbest[curr_best_idx])
                        best_route = gbest
                    end
                end

                best_route = fix_start(best_route, st_idx)
                return best_route, best_d
            end

            # ==================== 标准 模拟退火算法SA ====================
            function tsp_sa_standard(n, D, st_idx, max_iter)
                curr = shuffle(1:n)
                curr_d = calc_dist([curr; curr[1]], D)
                best_route = copy(curr)
                best_d = curr_d

                T = 100.0
                alpha = 0.9995

                for iter in 1:max_iter
                    r = rand()
                    if r < 0.3
                        new_sol = swap_mutate(curr)
                    elseif r < 0.6
                        new_sol = mutate_inverse(curr)
                    else
                        new_sol = insert_mutate(curr)
                    end

                    new_d = calc_dist([new_sol; new_sol[1]], D)
                    delta = new_d - curr_d

                    if delta < 0 || rand() < exp(-delta / T)
                        curr = new_sol
                        curr_d = new_d
                        if new_d < best_d
                            best_d = new_d
                            best_route = new_sol
                        end
                    end

                    T *= alpha
                end

                best_route = fix_start(best_route, st_idx)
                return best_route, best_d
            end

            # ==================== 算子 ====================
            function crossover_ox(p1, p2)
                n = length(p1)
                a = rand(1:n-2)
                b = a + rand(1:n-a-1)

                c1 = zeros(Int, n)
                c2 = zeros(Int, n)

                c1[a:b] = p1[a:b]
                c2[a:b] = p2[a:b]

                ptr = 1
                for i in 1:n
                    if !in(p2[i], c1)
                        while ptr >= a && ptr <= b
                            ptr += 1
                        end
                        if ptr <= n
                            c1[ptr] = p2[i]
                            ptr += 1
                        end
                    end
                end

                ptr = 1
                for i in 1:n
                    if !in(p1[i], c2)
                        while ptr >= a && ptr <= b
                            ptr += 1
                        end
                        if ptr <= n
                            c2[ptr] = p1[i]
                            ptr += 1
                        end
                    end
                end

                return c1, c2
            end

            function swap_mutate(ind)
                a = rand(1:length(ind))
                b = rand(1:length(ind))
                new_ind = copy(ind)
                new_ind[a], new_ind[b] = new_ind[b], new_ind[a]
                return new_ind
            end

            function mutate_inverse(ind)
                a = rand(1:length(ind)-1)
                b = a + rand(1:length(ind)-a)
                new_ind = copy(ind)
                new_ind[a:b] = new_ind[b:-1:a]
                return new_ind
            end

            function insert_mutate(ind)
                a = rand(1:length(ind))
                b = rand(1:length(ind))
                val = ind[a]
                new_ind = deleteat!(copy(ind), a)
                insert!(new_ind, b, val)
                return new_ind
            end

            function swap_towards(pos, target, rate)
                new_pos = copy(pos)
                for i in 1:length(pos)
                    if rand() < rate
                        idx = findfirst(==(target[i]), new_pos)
                        if idx !== nothing && idx != i
                            new_pos[i], new_pos[idx] = new_pos[idx], new_pos[i]
                        end
                    end
                end
                return new_pos
            end

            # ========== 1. 读取城市个数 ==========
            n = size(app.cityCoords, 1)
            gz_idx = findfirst(==("广州"), app.cityNames)
            if gz_idx === nothing
                app.TextArea.Value = "❌ 错误：城市列表中未找到'广州'"
                return
            end

            # ========== 2. 距离函数（经纬度 → 公里） ==========
            function haversine(lat1, lon1, lat2, lon2)
                R = 6371.0
                dlat = deg2rad(lat2 - lat1)
                dlon = deg2rad(lon2 - lon1)
                a = sin(dlat/2)^2 + cos(deg2rad(lat1))*cos(deg2rad(lat2))*sin(dlon/2)^2
                c = 2 * atan(sqrt(a), sqrt(1-a))
                return R * c
            end

            # 距离矩阵
            D = zeros(n, n)
            for i in 1:n
                for j in 1:n
                    D[i,j] = haversine(
                        app.cityCoords[i,1], app.cityCoords[i,2],
                        app.cityCoords[j,1], app.cityCoords[j,2]
                    )
                end
            end

            Random.seed!(1234)

            # 更新 App 显示
            if app.DropDown.Value=="遗传算法"
                routeGA, distGA = tsp_ga_standard(n, D, gz_idx, 100, 800)
                app.EditField5.Value = string(round(distGA, digits=2))
                path_cities = app.cityNames[routeGA]
                path_str = join(path_cities, " → ") * " → " * app.cityNames[routeGA[1]]
                app.TextArea.Value =  path_str
                coords = app.cityCoords
                route_coords = coords[routeGA, :]
                route_coords = [route_coords; coords[routeGA[1], :]']
                lat = route_coords[:, 1]
                lon = route_coords[:, 2]
                TyAppDesigner.plot(app.UIAxes, lon, lat, "b-o")
                title(app.UIAxes, "TSP 最优路径图")
                xlabel(app.UIAxes, "经度")
                ylabel(app.UIAxes, "纬度")
                grid(app.UIAxes, "on")

            elseif app.DropDown.Value=="粒子群算法"
                routePSO, distPSO = tsp_pso_standard(n, D, gz_idx, 100, 1500)
                app.EditField5.Value = string(round(distPSO, digits=2))
                path_cities = app.cityNames[routePSO]
                path_str = join(path_cities, " → ") * " → " * app.cityNames[routePSO[1]]
                app.TextArea.Value =  path_str
                coords = app.cityCoords
                route_coords = coords[routePSO, :]
                route_coords = [route_coords; coords[routePSO[1], :]']
                lat = route_coords[:, 1]
                lon = route_coords[:, 2]
                TyAppDesigner.plot(app.UIAxes, lon, lat, "b-o")
                title(app.UIAxes, "TSP 最优路径图")
                xlabel(app.UIAxes, "经度")
                ylabel(app.UIAxes, "纬度")
                grid(app.UIAxes, "on")

            elseif app.DropDown.Value=="模拟退火算法"
                routeSA, distSA = tsp_sa_standard(n, D, gz_idx, 80000)
                app.EditField5.Value = string(round(distSA, digits=2))
                path_cities = app.cityNames[routeSA]
                path_str = join(path_cities, " → ") * " → " * app.cityNames[routeSA[1]]
                app.TextArea.Value =  path_str
                coords = app.cityCoords
                route_coords = coords[routeSA, :]
                route_coords = [route_coords; coords[routeSA[1], :]']
                lat = route_coords[:, 1]
                lon = route_coords[:, 2]
                TyAppDesigner.plot(app.UIAxes, lon, lat, "b-o")
                title(app.UIAxes, "TSP 最优路径图")
                xlabel(app.UIAxes, "经度")
                ylabel(app.UIAxes, "纬度")
                grid(app.UIAxes, "on")
            end

        end

        # Button3PushedFcn function:Button3
        function Button3PushedFcn(app,event)

            # 清空导入的数据
            app.cityCoords = zeros(50, 2)
            app.cityNames = String[]
            
            # 清空最优距离
            app.EditField5.Value = ""
            
            # 清空最优路径
            app.TextArea.Value = ""
            
            # 清空绘图
            # 同元专用：强制清空画布，永不报错！
            TyAppDesigner.plot(app.UIAxes, [0], [0])  # 画一个空点覆盖
            
            
            println("✅ 已重置所有数据")
      
        end

        # Button2PushedFcn function:Button2
        function Button2PushedFcn(app,event)
            # 检查是否有结果
            if isempty(app.cityNames) || isempty(app.TextArea.Value)
                app.TextArea.Value = "❌ 没有可导出的数据，请先运行算法"
                return
            end

            # 获取算法名
            algo_name = app.DropDown.Value

            # 获取距离和路径
            dist_str = app.EditField5.Value
            path_str = app.TextArea.Value

            if isempty(dist_str) || isempty(path_str)
                app.TextArea.Value = "❌ 数据不完整，无法导出"
                return
            end

            # ===== 【自选文件夹】弹出选择导出目录 =====
            export_dir = uigetdir("选择导出结果的文件夹")
            
            # 如果用户取消选择，直接退出
            if export_dir == ""
                app.TextArea.Value = "❌ 已取消导出"
                return
            end

            # 导出文件名（固定/可修改）
            export_filename = "TSP_结果汇总.csv"
            export_path = joinpath(export_dir, export_filename)

            # ===== 构造一行数据 =====
            # 把路径中的箭头换成分号（避免 CSV 逗号冲突）
            clean_path = replace(path_str, " → " => ";")

            # CSV 一行
            line = "$algo_name,$dist_str,\"$clean_path\"\n"

            # ===== 判断文件是否存在 =====
            file_exists = isfile(export_path)

            open(export_path, "a") do f
                # 如果文件不存在，先写表头
                if !file_exists
                    header = "算法名称,最优距离(km),最优路径\n"
                    write(f, header)
                end
                write(f, line)
            end

            app.TextArea.Value = "✅ 已追加导出到 CSV 文件！\n\n📄 文件路径：\n$export_path"
            println("✅ 已追加导出到 CSV：$export_path")
        end

        # Create UIFigure and components
        function createComponents(app)
            # Create UIFigure
            app.UIFigure = TyAppDesigner.uifigure(Visible=false)
            app.UIFigure.Position = [100,100,808,764]
            app.UIFigure.Color = [0.8,0.8,0.8]
            app.UIFigure.Name = raw"Syslab App"

            # Create Label
            app.Label = TyAppDesigner.uilabel(app.UIFigure)
            app.Label.Position = [2,1,807,107]
            app.Label.Text = raw"基于启发式算法的TSP问题最优路径及可视化设计"
            app.Label.FontSize = 24
            app.Label.FontColor = [0.15,0.15,0.15]

            # Create DropDown
            app.DropDown = TyAppDesigner.uidropdown(app.UIFigure)
            app.DropDown.Position = [21,190,228,66]
            app.DropDown.Label = raw"算法选择"
            app.DropDown.FontSize = 18
            app.DropDown.Items = [raw"遗传算法",raw"粒子群算法",raw"模拟退火算法"]
            app.DropDown.Value = raw"遗传算法"
            app.DropDown.ItemsData = [raw"遗传算法",raw"粒子群算法",raw"模拟退火算法"]

            # Create EditField
            app.EditField = TyAppDesigner.uieditfield(app.UIFigure)
            app.EditField.Position = [21,114,110,69]
            app.EditField.Label = raw"姓名"
            app.EditField.Editable = false
            app.EditField.FontSize = 14
            app.EditField.Value = raw""

            # Create EditField2
            app.EditField2 = TyAppDesigner.uieditfield(app.UIFigure)
            app.EditField2.Position = [145,113,164,70]
            app.EditField2.Label = raw"学号"
            app.EditField2.Editable = false
            app.EditField2.FontSize = 14
            app.EditField2.Value = raw""

            # Create EditField3
            app.EditField3 = TyAppDesigner.uieditfield(app.UIFigure)
            app.EditField3.Position = [320,112,119,71]
            app.EditField3.Label = raw"班级"
            app.EditField3.Editable = false
            app.EditField3.FontSize = 14
            app.EditField3.Value = raw""

            # Create EditField4
            app.EditField4 = TyAppDesigner.uieditfield(app.UIFigure)
            app.EditField4.Position = [458,113,338,70]
            app.EditField4.Label = raw"完成时间"
            app.EditField4.Editable = false
            app.EditField4.FontSize = 14

            # Create Button
            app.Button = TyAppDesigner.uibutton(app.UIFigure)
            app.Button.Position = [51,359,118,33]
            app.Button.Text = raw"开始求解"
            app.Button.ButtonPushedFcn = raw"ButtonPushedFcn"

            # Create Button2
            app.Button2 = TyAppDesigner.uibutton(app.UIFigure)
            app.Button2.Position = [49,512,122,32]
            app.Button2.Text = raw"导出结果"
            app.Button2.ButtonPushedFcn = raw"Button2PushedFcn"

            # Create Button3
            app.Button3 = TyAppDesigner.uibutton(app.UIFigure)
            app.Button3.Position = [50,441,121,31]
            app.Button3.Text = raw"重置"
            app.Button3.ButtonPushedFcn = raw"Button3PushedFcn"

            # Create EditField5
            app.EditField5 = TyAppDesigner.uieditfield(app.UIFigure)
            app.EditField5.Position = [21,629,213,36]
            app.EditField5.Label = raw"最优距离(km)"
            app.EditField5.FontSize = 18
            app.EditField5.Editable = false

            # Create TextArea
            app.TextArea = TyAppDesigner.uitextarea(app.UIFigure)
            app.TextArea.Position = [259,212,536,217]
            app.TextArea.Label = raw"最优路径"
            app.TextArea.HorizontalAlignment = raw"left"
            app.TextArea.FontSize = 18
            app.TextArea.Editable = false

            # Create Button5
            app.Button5 = TyAppDesigner.uibutton(app.UIFigure)
            app.Button5.Position = [53,283,116,32]
            app.Button5.Text = raw"导入数据"
            app.Button5.ButtonPushedFcn = raw"Button5PushedFcn"

            # Create UIAxes
            app.UIAxes = TyAppDesigner.uiaxes(app.UIFigure)
            app.UIAxes.Position = [313,441,482,313]

            # Show the figure after all components are created
            app.UIFigure.Visible= true
        end

        # App creation
        function initApp(app)
            # Create UIFigure and components
            app.createComponents()

            # Register the app with App Designer
            TyAppDesigner.registerApp(app, app.UIFigure; startup_function="StartupFcn")

            # Execute the startup function
            app.StartupFcn()

            return app
        end

        # App deletion
        function delete(app)
            # Delete UIFigure when app is deleted
            TyAppDesigner.delete(app, app.UIFigure)
        end
    end

    # Create an APP instance
    Instance = App().initApp()
end